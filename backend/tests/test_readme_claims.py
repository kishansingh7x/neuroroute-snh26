from eval.check_readme import verify_readme_claims

def test_readme_claims_match_artifacts() -> None:
    assert not verify_readme_claims()
