# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from uuid import uuid4

import pytest
from pydantic import TypeAdapter
from pydantic import ValidationError

from deep_researcher_agent.evolution.schemas.common import ArtifactRef
from deep_researcher_agent.evolution.schemas.common import DatasetMetadata
from deep_researcher_agent.evolution.schemas.common import SafeURI
from deep_researcher_agent.evolution.schemas.common import TaskMetadata
from deep_researcher_agent.evolution.schemas.dataset import Dataset
from deep_researcher_agent.evolution.schemas.dataset import DatasetSnapshot
from deep_researcher_agent.evolution.schemas.trajectory import Trajectory


@pytest.fixture
def artifact():
    return ArtifactRef(
        artifact_id=uuid4(),
        uri="artifact://test/manifest",
        immutable_version="1",
        digest="sha256:" + "a" * 64,
        media_type="application/json",
    )


@pytest.mark.parametrize("scheme", ("artifact", "document", "trace"))
def test_uri_accepts_internal_schemes(scheme):
    uri = f"{scheme}://namespace/name"
    assert TypeAdapter(SafeURI).validate_python(uri) == uri


@pytest.mark.parametrize(
    "uri",
    (
        "",
        "http://host/a",
        "https://host/a",
        "file:///a",
        "trace://",
        "trace://user:password@host/path",  # pragma: allowlist secret (synthetic rejected URI)
        "trace://h/p?",
        "trace://h/p#",
        "trace://h/../p",
        "trace://h/%2e%2e/p",
        "trace://h/%252e%252e/p",
        "trace://h/\n",
    ),
)
def test_uri_rejects_unsafe_structure(uri):
    with pytest.raises(ValidationError):
        TypeAdapter(SafeURI).validate_python(uri)


def test_metadata():
    dataset = DatasetMetadata(language="en", tags=("robotics",))
    assert DatasetMetadata.model_validate_json(dataset.model_dump_json()) == dataset
    assert TaskMetadata(split="TRAIN", difficulty="BEGINNER").model_dump(mode="json")["split"] == "TRAIN"
    for fields in (
        {"language": "a" * 129},
        {"tags": ["x"] * 33},
        {"tags": ["x" * 65]},
        {"domain": {"nested": 1}},
        {"prompt": "x"},
        {"tags": ["😀" * 64] * 32},
    ):
        with pytest.raises(ValidationError):
            DatasetMetadata.model_validate(fields)
    for source in ('{"language":"en","language":"fr"}', '{"language":NaN}'):
        with pytest.raises(ValidationError):
            DatasetMetadata.model_validate_json(source)


def test_dataset_round_trip_and_constraints(artifact):
    data = dict(
        dataset_id=uuid4(),
        scope_id=uuid4(),
        name="sample",
        version="1",
        schema_version="1",
        source_type="JSONL",
        manifest_ref=artifact,
        sample_count=0,
        status="ACTIVE",
        created_at="2026-01-01T00:00:00Z",
    )
    dataset = Dataset.model_validate(data)
    assert Dataset.model_validate_json(dataset.model_dump_json()) == dataset
    assert dataset.model_dump(mode="json")["created_at"] == "2026-01-01T00:00:00.000000Z"
    for changes in (
        {"sample_count": False},
        {"status": "RETIRED"},
        {"manifest_ref": None},
        {"scope_id": "invalid"},
        {"created_at": "2026-01-01T00:00:00"},
    ):
        with pytest.raises(ValidationError):
            Dataset.model_validate(data | changes)
    with pytest.raises(ValidationError, match="frozen"):
        dataset.version = "2"


def test_dataset_selection(artifact):
    fields = {
        "ALL": {},
        "FILTER": {"filter_ref": artifact},
        "SAMPLE": {"sample_size": 1, "random_seed": 0},
        "EXPLICIT": {"selected_item_ids_ref": artifact},
    }
    for mode, expected in fields.items():
        snapshot = DatasetSnapshot(selection_mode=mode, **expected)
        assert DatasetSnapshot.model_validate_json(snapshot.model_dump_json()) == snapshot
        for other_mode, unexpected in fields.items():
            if other_mode != mode:
                with pytest.raises(ValidationError):
                    DatasetSnapshot(selection_mode=mode, **unexpected)
    with pytest.raises(ValidationError):
        DatasetSnapshot(selection_mode="SAMPLE", sample_size=0, random_seed=0)


def test_trajectory_observations_are_independent():
    fields = dict(
        run_id=uuid4(),
        relay_root_uuid="sid",
        root_link_status="LINKED",
        trace_format="ATOF_JSONL",
        trace_uri="trace://test/trace",
        atof_export_status="EXPORTED",
        exported_at="2026-01-01T00:00:00Z",
    )
    trajectory = Trajectory.model_validate(fields)
    assert trajectory.event_completeness == "UNKNOWN"
    assert Trajectory.model_validate_json(trajectory.model_dump_json()) == trajectory
    for changes in ({"trace_format": "OTLP"}, {"root_link_status": "UNKNOWN"}, {"event_count": True}):
        with pytest.raises(ValidationError):
            Trajectory.model_validate(fields | changes)
