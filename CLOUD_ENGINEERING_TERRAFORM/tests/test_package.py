"""Offline tests: no AWS, Terraform, Docker or live database are invoked."""
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import re
import sys
import unittest
from unittest.mock import patch, Mock
import os
import tarfile

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import cloud_deploy as cd

class PackageTests(unittest.TestCase):
    def test_root_module_contract(self):
        root="\n".join(x.read_text() for x in ROOT.glob("*.tf"))
        mods=dict(re.findall(r'module\s+"(\w+)"\s*\{\s*source\s*=\s*"\./modules/(\w+)"',root))
        self.assertEqual(len(mods),12)
        for name,directory in mods.items():
            path=ROOT/"modules"/directory
            self.assertTrue(all((path/x).is_file() for x in ("main.tf","variables.tf","outputs.tf","versions.tf")))
            # These root modules use flat assignments only.
            block=re.search(r'module\s+"'+name+r'"\s*\{(.*?)\n\}',root,re.S).group(1)
            decl=set(re.findall(r'variable\s+"(\w+)"', (path/"variables.tf").read_text()))
            args=set(re.findall(r'^\s*(\w+)\s*=',block,re.M))-{"source","depends_on"}
            self.assertEqual(args,decl,name)
        for mod,out in re.findall(r'module\.(\w+)\.(\w+)',root):
            declared=(ROOT/"modules"/mods[mod]/"outputs.tf").read_text()
            self.assertRegex(declared,r'output\s+"'+out+r'"')
    def test_all_variable_references(self):
        for folder in [ROOT,*[x for x in (ROOT/"modules").iterdir() if x.is_dir()]]:
            source="\n".join(x.read_text() for x in folder.glob("*.tf"))
            decl=set(re.findall(r'variable\s+"(\w+)"',source))
            refs=set(re.findall(r'\bvar\.(\w+)',source))
            self.assertFalse(refs-decl,str(folder)+str(refs-decl))
    def test_approved_config(self):
        cfg=cd.read_tfvars()
        self.assertEqual(cfg["aws_region"],"ap-south-1")
        self.assertTrue(cfg["db_multi_az"])
        self.assertGreaterEqual(cfg["redis_replicas"],1)
        self.assertEqual(cfg["sagemaker_instance"],"ml.m5.large")
        net=(ROOT/"modules/vpc/main.tf").read_text()
        self.assertRegex(net,r'resource "aws_nat_gateway" "this"\s*\{\s*count\s*=\s*2')
        self.assertIn("nat_gateway_id = aws_nat_gateway.this[count.index].id",net)
    def test_plan_never_applies(self):
        with patch.object(sys,"argv",["cloud_deploy.py","plan"]), patch.object(cd,"configure"),patch.object(cd,"preflight"),patch.object(cd,"init"),patch.object(cd,"planned") as p,patch.object(cd,"apply") as a,patch.object(cd,"docker_build") as b:
            cd.main()
            p.assert_called_once()
            a.assert_not_called()
            b.assert_not_called()
    def test_declined_apply(self):
        with patch("builtins.input",return_value="NO"),patch.object(cd,"tf") as tf:
            with self.assertRaises(RuntimeError):
                cd.apply("fake-saved-plan","APPLY")
            tf.assert_not_called()
    def test_secret_separation(self):
        s=(ROOT/"modules/secrets_manager/main.tf").read_text()
        self.assertNotIn("django_key",s)
        self.assertIn("db_runtime",s)
        self.assertIn("demo_password",s)
        self.assertIn("redis_password",s)
        with patch.object(cd,"SECRET_VALUES",["TOPSECRET"]):
            self.assertEqual(cd.redact("prefix TOPSECRET suffix"),"prefix [REDACTED] suffix")
    def test_cloud_adapter_contract(self):
        code=(ROOT/"fleet_cloud/postgres.py").read_text()
        self.assertIn("pg_advisory_xact_lock",code)
        self.assertIn("RETURNING id",code)
        self.assertIn('sslmode="verify-full"',code)
        self.assertIn("CREATE UNIQUE INDEX",code)
        bootstrap=(ROOT/"fleet_cloud/bootstrap.py").read_text()
        self.assertIn("NOCREATEDB NOCREATEROLE",bootstrap)
        self.assertIn("REVOKE CREATE ON SCHEMA",bootstrap)
    def test_artifact_tar_layout(self):
        fleet=Path(os.environ.get("FLEET_SOURCE",str(ROOT.parent)))
        if not (fleet/"SAVED_MODELS").is_dir():self.skipTest("Fleet source not beside Terraform folder")
        with patch.object(cd,"ROOT",fleet),patch.object(cd,"aws",return_value=""),patch.object(cd,"aj",return_value={}):
            keys=cd.model_upload({"bucket":"offline-test-only"})
            self.assertEqual(set(keys),{"ML01","ML04"})
            for mid,key in keys.items():
                self.assertRegex(key,r"models/"+mid+r"/[a-f0-9]{64}/model.tar.gz")
                archives=list((ROOT/"build").glob(mid+"-*.tar.gz"))
                self.assertTrue(archives)
                with tarfile.open(archives[0]) as tar:self.assertEqual(set(tar.getnames()),{"pipeline.joblib","metadata.json"})
if __name__=="__main__":
    unittest.main()
