import pandas as pd
import pandera.errors
import pytest

from src import db
from src.export_production import merge
from src.generate import make_history
from src.quality_gate import passes
from src.simulator import simulate
from src.validate_data import schema


@pytest.fixture(scope="module")
def small():
    return make_history(days=6, seed=1, stores=2, products=3)


def test_generator_is_reproducible(small):
    pd.testing.assert_frame_equal(small, make_history(6, 1, 2, 3))


def test_longer_simulation_keeps_the_past(small):
    longer = make_history(8, 1, 2, 3)
    pd.testing.assert_frame_equal(longer.iloc[:len(small)], small)


def test_drift_raises_sales_only_after_start():
    def sales(drift_from):
        hours = list(simulate(480, 1, 3, 5, drift_from=drift_from))
        return [sum(e["qty_sold"] for e in h) for h in hours]
    normal, drift = sales(None), sales(240)
    assert drift[:240] == normal[:240]
    assert sum(drift[240:]) > 1.3 * sum(normal[240:])


def test_contract(small):
    schema.validate(small)
    bad = small.copy()
    bad.loc[0, "stock"] = -1
    with pytest.raises(pandera.errors.SchemaError):
        schema.validate(bad)


def test_gate():
    gate = {"min_recall": 0.85, "min_precision": 0.25}
    assert passes({"test_recall": 0.9, "test_precision": 0.3}, gate)
    assert not passes({"test_recall": 0.8, "test_precision": 0.9}, gate)
    assert not passes({"test_recall": 1.0, "test_precision": 0.07}, gate)


def test_upsert_does_not_duplicate(tmp_path, small):
    engine = db.engine(f"sqlite:///{tmp_path}/t.db")
    rows = small.head(5).to_dict("records")
    db.upsert(engine, db.sales_events, rows)
    db.upsert(engine, db.sales_events, rows)
    assert len(pd.read_sql("SELECT * FROM sales_events", engine)) == 5


def test_merge_keeps_one_row_per_key(small):
    assert len(merge(small, small.tail(10))) == len(small)
