"""Model wrappers and baselines."""

try:
    from tsfm_finance.models.finlite import FinancialPatchTransformer, FinLiteTSMixer
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    FinancialPatchTransformer = None
    FinLiteTSMixer = None

__all__ = ["FinancialPatchTransformer", "FinLiteTSMixer"]
