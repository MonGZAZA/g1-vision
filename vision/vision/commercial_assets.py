"""Reviewed Intel model artifact identities (publisher SHA384 checksums)."""
from pathlib import Path

AGE_DIR = Path(__file__).resolve().parents[1] / "models" / "age_gender_retail"
AGE_BASE = "https://storage.openvinotoolkit.org/repositories/open_model_zoo/2023.0/models_bin/1/age-gender-recognition-retail-0013/FP32/"
AGE_FILES = {
    "age-gender-recognition-retail-0013.xml": "ab3efa2de0566ceba6e1b3c55774ad9e93e71f9be81506df90d4e7a8055aa98673211af6ef91d848d78849c0cdcb72bc",
    "age-gender-recognition-retail-0013.bin": "a84d760d1d287b7105879c5e93cf5ebd6cbbd34fa809068b118c6adefc62448fefd8d06322dd2266f5ed98b8dd3901fc",
}
AGE_LICENSE = "https://github.com/openvinotoolkit/open_model_zoo/blob/master/models/intel/age-gender-recognition-retail-0013/model.yml"
