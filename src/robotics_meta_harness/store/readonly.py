# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read-only virtual FilesystemBackend mounting /history/ into the Meta agent."""

from pathlib import Path

from deepagents.backends import FilesystemBackend
from deepagents.backends.protocol import PERMISSION_DENIED
from deepagents.backends.protocol import DeleteResult
from deepagents.backends.protocol import EditResult
from deepagents.backends.protocol import FileUploadResponse
from deepagents.backends.protocol import WriteResult


class ReadOnlyFilesystemBackend(FilesystemBackend):
    """Virtual-rooted read-only filesystem view; blocks all mutations and path escapes."""

    def __init__(self, root_dir: str | Path, *, max_file_size_mb: int = 10) -> None:
        super().__init__(root_dir=root_dir, virtual_mode=True, max_file_size_mb=max_file_size_mb)

    def write(self, file_path: str, content: str) -> WriteResult:
        return WriteResult(error=f"Error writing '{file_path}': /history/ is a read-only host archive")

    def edit(
        self,
        file_path: str,
        old_string: str,
        new_string: str,
        replace_all: bool = False,
    ) -> EditResult:
        return EditResult(error=f"Error editing '{file_path}': /history/ is a read-only host archive")

    def delete(self, file_path: str) -> DeleteResult:
        return DeleteResult(error=f"Error deleting '{file_path}': /history/ is a read-only host archive")

    def upload_files(self, files: list[tuple[str, bytes]]) -> list[FileUploadResponse]:
        return [FileUploadResponse(path=path, error=PERMISSION_DENIED) for path, _ in files]
