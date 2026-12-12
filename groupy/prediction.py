"""Explicit, in-process predictors. No model deserialization or optional ML imports."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from math import isfinite
from numbers import Real
from typing import Any

from rdkit import Chem

from groupy import __version__
from groupy.chem import ensure_mol
from groupy.gp_calculator import Calculator
from groupy.gp_counter import Counter


DEFAULT_MODEL = "mg-stepwise"
_RESERVED = {"sample_id", "smiles", "model_id", "model_version", "fingerprint_version", "note", "error",
             "prediction_status", "domain_warning", "property_notes"}
Record = dict[str, Any]


@dataclass(frozen=True)
class Sample:
    """One valid model input and its zero-based position before filtering."""

    sample_id: int
    features: Any


@dataclass(frozen=True)
class MGModel:
    """An existing Groupy calculation with a fixed parameter set."""

    model_id: str
    name: str
    parameter_type: str
    version: str = __version__
    fingerprint_version: str = "current"

    def predict(self, smiles: Iterable[str], *, extended: bool, check_hydrocarbon: bool) -> list[Record]:
        calculator = Calculator()
        return [
            calculator.calculate_a_mol(
                value, parameter_type=self.parameter_type, extended=extended,
                check_hydrocarbon=check_hydrocarbon, diagnostics=True,
            )
            for value in smiles
        ]


@dataclass(frozen=True, kw_only=True)
class BatchModel:
    """One batch callback with either a pinned fingerprint or a custom graph builder.

    Return sample_id with each output mapping, in any order. Use property
    keys that include units, for example "Tb/K". Preprocessing belongs to the model.
    """

    model_id: str
    name: str
    version: str
    outputs: tuple[str, ...]
    predict_batch: Callable[[list[Sample]], Iterable[Mapping[str, float | int | None]]]
    fingerprint_version: str | None = None
    build_graph: Callable[[Chem.Mol], Any] | None = None

    def __post_init__(self):
        if not all(isinstance(s, str) and s.strip() for s in (self.model_id, self.name, self.version)):
            raise ValueError("model_id, name and version must be nonempty strings.")
        if (self.fingerprint_version is None) == (self.build_graph is None):
            raise ValueError("Specify exactly one of fingerprint_version or build_graph.")
        if self.fingerprint_version not in (None, "current", "legacy"):
            raise ValueError("Unknown fingerprint_version.")
        if not callable(self.predict_batch) or (self.build_graph is not None and not callable(self.build_graph)):
            raise TypeError("Prediction and graph callbacks must be callable.")
        if (not isinstance(self.outputs, tuple) or not self.outputs
                or any(not isinstance(k, str) or not k.strip() or k in _RESERVED for k in self.outputs)
                or len(set(self.outputs)) != len(self.outputs)):
            raise ValueError("outputs must be a tuple of unique, nonempty property names.")

    def predict(self, smiles: Iterable[str], *, extended: bool, check_hydrocarbon: bool) -> list[Record]:
        if extended or not check_hydrocarbon:
            raise ValueError("Extended properties and hydrocarbon options apply only to MG models.")
        counter = Counter(fingerprint_version=self.fingerprint_version) if self.build_graph is None else None
        records = []
        inputs = []
        for sample_id, value in enumerate(smiles):
            record = {"smiles": value, **dict.fromkeys(self.outputs)}
            records.append(record)
            try:
                if not isinstance(value, str):
                    record["smiles"] = None
                    raise ValueError("Expected a SMILES string.")
                mol = ensure_mol(value)
                if counter is not None:
                    item = counter.get_group_fingerprint(mol, strict=True)
                else:
                    if len(Chem.GetMolFrags(mol)) != 1:
                        raise ValueError("Expected one connected molecule.")
                    item = self.build_graph(mol)
                    if item is None:
                        raise ValueError("Graph builder returned no graph.")
            except ValueError as exc:
                record["error"] = str(exc)
                continue
            inputs.append(Sample(sample_id, item))

        if inputs:
            self._assign_predictions(inputs, records)
        return records

    def _assign_predictions(self, inputs: list[Sample], records: list[Record]) -> None:
        pending = {s.sample_id for s in inputs}
        expected_keys = {"sample_id", *self.outputs}
        for prediction in self.predict_batch(inputs):
            if not isinstance(prediction, Mapping) or prediction.keys() != expected_keys:
                raise ValueError(f"{self.model_id}: expected sample_id and exactly these outputs: {self.outputs}.")
            sample_id = prediction["sample_id"]
            if type(sample_id) is not int or sample_id not in pending:
                raise ValueError(f"{self.model_id}: unknown or duplicate sample_id {sample_id!r}.")
            pending.remove(sample_id)
            for key in self.outputs:
                value = prediction[key]
                if value is not None:
                    if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value):
                        raise ValueError(f"{self.model_id}: expected a finite number or None for {key}.")
                    records[sample_id][key] = float(value)
        if pending:
            raise ValueError(f"{self.model_id}: missing predictions for sample_id {sorted(pending)}.")


_BUILTINS = (
    MGModel(DEFAULT_MODEL, "MG - Stepwise", "step_wise"),
    MGModel("mg-simultaneous", "MG - Simultaneous", "simultaneous"),
)


class ModelRegistry:
    """An application-local catalog. Register trusted callbacks explicitly."""

    def __init__(self):
        self._models: dict[str, MGModel | BatchModel] = {model.model_id: model for model in _BUILTINS}

    def register(self, model: BatchModel) -> None:
        if not isinstance(model, BatchModel):
            raise TypeError("Expected a BatchModel.")
        if model.model_id in self._models:
            raise ValueError(f"Duplicate model ID: {model.model_id}")
        self._models[model.model_id] = model

    def get(self, model_id: str) -> MGModel | BatchModel:
        if model_id not in self._models:
            raise ValueError(f"Unknown prediction model: {model_id}")
        return self._models[model_id]

    def list_models(self) -> list[Record]:
        return [
            {
                "model_id": model.model_id,
                "name": model.name,
                "model_version": model.version,
                "input": "mg" if isinstance(model, MGModel) else (
                    "graph" if model.build_graph is not None else "fingerprint"
                ),
                "fingerprint_version": model.fingerprint_version,
            }
            for model in self._models.values()
        ]


def predict_many_smiles(
    smiles_values: Iterable[str],
    *,
    model: str = DEFAULT_MODEL,
    registry: ModelRegistry | None = None,
    extended: bool = False,
    check_hydrocarbon: bool = True,
) -> list[Record]:
    """Return source-labeled records in input order, with diagnostics for MG models."""
    if isinstance(smiles_values, str):
        raise TypeError("Pass a sequence of SMILES, or use predict_smiles for one string.")
    predictor = (registry or ModelRegistry()).get(model)
    records = predictor.predict(smiles_values, extended=extended, check_hydrocarbon=check_hydrocarbon)
    for sample_id, record in enumerate(records):
        record.update(sample_id=sample_id, model_id=predictor.model_id, model_version=predictor.version,
                      fingerprint_version=predictor.fingerprint_version)
    return records


def predict_smiles(
    smiles: str,
    *,
    model: str = DEFAULT_MODEL,
    registry: ModelRegistry | None = None,
    extended: bool = False,
    check_hydrocarbon: bool = True,
) -> Record:
    """Predict one molecule with the same options as predict_many_smiles."""
    return predict_many_smiles(
        [smiles], model=model, registry=registry, extended=extended, check_hydrocarbon=check_hydrocarbon,
    )[0]
