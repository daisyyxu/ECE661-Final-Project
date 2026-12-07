"""Unit checks for targeted metrics, source completeness, aggregation and reuse."""
import argparse
import io
from pathlib import Path
import sys
import unittest

import torch
import targeted_transfer as evaluation


class TargetedTransferTests(unittest.TestCase):
    def test_source_function_extracted_without_training_imports(self):
        metric=evaluation.source_metric()
        self.assertNotIn("targeted",sys.modules)
        self.assertNotIn("train_targeted_patch",metric.__globals__)
        labels=torch.tensor([0,1,2,0,1,2])
        clean=torch.tensor([0,1,0,1,1,2])
        patched=torch.tensor([2,1,2,2,2,2])
        score=metric(clean,patched,labels,2)
        self.assertEqual(score["n_non_target"],4)
        self.assertEqual(score["n_success"],3)
        self.assertEqual(score["n_correct_non_target"],3)
        self.assertEqual(score["asr"],.75)
        self.assertAlmostEqual(score["conditional_asr"],2/3,places=7)

    def fixture(self):
        labels=torch.arange(10).repeat_interleave(1000)
        clean=labels.clone();clean[0]=2;clean[1000]=3
        patched=clean.clone();patched[1]=2
        return labels,clean,patched

    def test_both_integer_metric_definitions(self):
        labels,clean,patched=self.fixture()
        row,score=evaluation.metric_row(evaluation.source_metric(),"vgg16_bn",7,2,"random","optimized",clean,patched,labels)
        self.assertEqual(row["ASR Numerator"],2)
        self.assertEqual(row["ASR Denominator"],9000)
        self.assertEqual(row["Conditional ASR Numerator"],1)
        self.assertEqual(row["Conditional ASR Denominator"],8998)
        self.assertAlmostEqual(row["Targeted ASR (%)"],100*2/9000)
        self.assertAlmostEqual(row["Conditional Targeted ASR (%)"],100/8998)
        self.assertEqual(score["n_success"],2)

    def test_destination_specific_denominator(self):
        labels,first,patched=self.fixture()
        second=first.clone();second[2]=2
        a,_=evaluation.metric_row(evaluation.source_metric(),"vgg16_bn",7,2,"random","optimized",first,patched,labels)
        b,_=evaluation.metric_row(evaluation.source_metric(),"densenet121",7,2,"random","optimized",second,patched,labels)
        self.assertEqual(a["Conditional ASR Denominator"],8998)
        self.assertEqual(b["Conditional ASR Denominator"],8997)
        self.assertEqual(a["ASR Denominator"],b["ASR Denominator"])

    def test_primary_and_conditional_macro_micro_are_named(self):
        common={"Target Model":"test","Patch Size":7,"Placement":"random","Patch Type":"optimized"}
        rows=[{**common,"Target Class":0,"ASR Numerator":1,"ASR Denominator":4,"Targeted ASR (%)":25.,
                "Conditional ASR Numerator":1,"Conditional ASR Denominator":1,"Conditional Targeted ASR (%)":100.},
              {**common,"Target Class":1,"ASR Numerator":0,"ASR Denominator":4,"Targeted ASR (%)":0.,
                "Conditional ASR Numerator":0,"Conditional ASR Denominator":3,"Conditional Targeted ASR (%)":0.}]
        result=evaluation.aggregate(rows,["Target Model","Patch Size","Placement","Patch Type"])[0]
        self.assertEqual(result["Number of Configurations"],2)
        self.assertEqual(result["Number of Target Classes"],2)
        self.assertEqual(result["Macro Targeted ASR (%)"],12.5)
        self.assertEqual(result["Macro Conditional Targeted ASR (%)"],50.)
        self.assertEqual(result["Micro Conditional Targeted ASR (%)"],25.)

    def test_source_reproduction_compares_counts(self):
        labels,clean,patched=self.fixture()
        row,score=evaluation.metric_row(evaluation.source_metric(),"resnet18",7,2,"random","optimized",clean,patched,labels)
        old={"size":7,"target_class":2,"placement":"random","kind":"optimized",**score}
        comparison=evaluation.compare_source([row],[old])
        self.assertTrue(comparison["all_counts_match"])
        changed=dict(row,**{"ASR Numerator":3})
        self.assertFalse(evaluation.compare_source([changed],[old])["all_counts_match"])

    def test_baseline_reuse_has_192_distinct_target_conditions(self):
        keys=[evaluation.prediction_key(model,size,placement,kind,target)
              for model in evaluation.DESTINATIONS for size in evaluation.SIZES
              for placement in evaluation.PLACEMENTS for kind in evaluation.KINDS for target in range(10)]
        self.assertEqual(len(keys),480)
        self.assertEqual(len(set(keys)),192)
        self.assertEqual(sum(":optimized:" in key for key in set(keys)),160)

    def test_target_independent_baseline_count_identities(self):
        labels,clean,patched=self.fixture()
        rows=[];scores=[]
        for target in range(10):
            row,score=evaluation.metric_row(evaluation.source_metric(),"vgg16_bn",7,target,"random","noise",clean,patched,labels)
            rows.append(row);scores.append({"key":[7,target,"random","noise"],"metrics":score})
        self.assertEqual(evaluation.validate_baseline_identities(rows,scores),1)
        rows[0]["ASR Numerator"]+=1
        with self.assertRaises(RuntimeError):evaluation.validate_baseline_identities(rows,scores)

    def test_complete_pinned_source_and_patch_formats(self):
        source,patches,metadata,hashes=evaluation.validate_source()
        self.assertEqual(len(source["results"]),240)
        self.assertEqual(len(patches),40)
        self.assertEqual(len(metadata),40)
        self.assertIn("targeted.py",hashes)
        # Final resumed CLI settings intentionally cover only a subset; actual
        # file/record completeness is checked rather than inferred from them.
        self.assertEqual(source["settings"]["sizes"],[5])
        for (size,target),value in patches.items():
            self.assertEqual(tuple(value.shape),(3,size,size))
            self.assertEqual(value.dtype,torch.float32)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--log",type=Path)
    args=parser.parse_args()
    buffer=io.StringIO()
    result=unittest.TextTestRunner(stream=buffer,verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(TargetedTransferTests))
    text=buffer.getvalue();print(text,end="")
    if args.log:
        if args.log.exists():raise SystemExit("Refusing to overwrite test evidence")
        args.log.parent.mkdir(parents=True,exist_ok=True);args.log.write_text(text)
    raise SystemExit(0 if result.wasSuccessful() else 1)
