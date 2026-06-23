"""
Version Database
================
Provides accurate version lookups from Phase 1 collected data.
Used to inject correct versions into prompts for the LLM.
"""

import json
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def _load(name):
    path = DATA_DIR / name
    if path.exists():
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return {}


class VersionDB:
    def __init__(self):
        self.pypi = _load("pypi_versions.json")
        self.matrix = _load("compatibility_matrix.json")

    def latest_version(self, package, offset=0):
        """Get latest stable version for a package."""
        import re
        pkg = self.pypi.get(package, {})
        versions = [v for v in pkg.get("versions", {}) if re.match(r"^\d+\.\d+\.\d+$", v)]
        versions.sort(key=lambda x: tuple(int(p) for p in x.split(".")))
        if not versions:
            return "0.0.0"
        idx = max(0, len(versions) - 1 - offset)
        return versions[idx]

    def torch_for_cuda(self, cuda_version):
        """Get torch versions compatible with a given CUDA version."""
        torch_cuda = self.matrix.get("torch_cuda", {})
        return torch_cuda.get(cuda_version, [self.latest_version("torch")])

    def cuda_for_torch(self, torch_version):
        """Get CUDA versions compatible with a given torch version."""
        torch_cuda = self.matrix.get("torch_cuda", {})
        result = []
        for cuda, torches in torch_cuda.items():
            if torch_version in torches:
                result.append(cuda)
        return result

    def tf_cuda_requirement(self, tf_version):
        """Get CUDA requirement for a TensorFlow version."""
        tf_cuda = self.matrix.get("tensorflow_cuda", {})
        return tf_cuda.get(tf_version, "unknown")

    def python_support(self, package, version):
        """Get Python version range for a package version."""
        py_support = self.matrix.get("python_support", {})
        pkg_support = py_support.get(package, {})
        return pkg_support.get(version, "3.8+")

    def get_pip_install(self, packages):
        """Generate a pip install command for a list of packages with versions."""
        parts = []
        for pkg in packages:
            ver = self.latest_version(pkg)
            parts.append(f"{pkg}=={ver}")
        return "pip install " + " ".join(parts)

    def get_llm_training_versions(self):
        """Get recommended versions for LLM training stack."""
        return {
            "torch": self.latest_version("torch"),
            "transformers": self.latest_version("transformers"),
            "accelerate": self.latest_version("accelerate"),
            "peft": self.latest_version("peft"),
            "bitsandbytes": self.latest_version("bitsandbytes"),
            "datasets": self.latest_version("datasets"),
            "trl": self.latest_version("trl"),
            "tokenizers": self.latest_version("tokenizers"),
            "deepspeed": self.latest_version("deepspeed"),
        }

    def version_table(self, packages_dict):
        """Generate a markdown version table."""
        lines = ["| Library | Version |", "|---------|---------|"]
        for name, ver in packages_dict.items():
            alias = {
                "torch": "PyTorch", "transformers": "Transformers",
                "accelerate": "Accelerate", "peft": "PEFT",
                "bitsandbytes": "bitsandbytes", "datasets": "Datasets",
                "trl": "TRL", "tokenizers": "Tokenizers",
                "deepspeed": "DeepSpeed", "xformers": "xFormers",
            }.get(name, name)
            lines.append(f"| {alias} | {ver} |")
        return "\n".join(lines)

    def get_latest_versions_block(self):
        """Get a formatted block of latest versions for prompt injection."""
        vers = self.get_llm_training_versions()
        lines = ["Current recommended versions:", "```"]
        for name, ver in vers.items():
            lines.append(f"{name}=={ver}")
        lines.append("```")
        return "\n".join(lines)
