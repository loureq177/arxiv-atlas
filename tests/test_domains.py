import pytest

from arxiv_atlas.domains import DOMAINS, MAJOR_DOMAINS, SUBJECT_DOMAINS, resolve_domains


def test_catalog_contains_major_fields_and_all_leaf_subjects():
    assert len(MAJOR_DOMAINS) == 8
    assert len(SUBJECT_DOMAINS) == 155
    assert len(DOMAINS) == 163


def test_resolve_domains_combines_major_and_specific_subjects():
    keys, sets, cats, name = resolve_domains(["ml", "q-bio.NC", "ml"])
    assert keys == ["ml", "q-bio.NC"]
    assert "cs:cs:LG" in sets
    assert "q-bio:q-bio:NC" in sets
    assert "cs.LG" in cats
    assert "q-bio.NC" in cats
    assert "Machine Learning" in name
    assert "Neurons and Cognition" in name


def test_resolve_domains_rejects_unknown_or_empty():
    with pytest.raises(ValueError, match="at least one"):
        resolve_domains([])
    with pytest.raises(ValueError, match="unknown domain"):
        resolve_domains(["alchemy"])
