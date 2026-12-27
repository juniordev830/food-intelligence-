"""Publicação local com restauração de arquivos em caso de falha."""

from __future__ import annotations

import os
import shutil
import stat
import tempfile
from pathlib import Path


def _snapshot(path: Path) -> tuple[int, ...] | None:
    """Identity and metadata without following the final component."""
    try:
        info = path.lstat()
    except FileNotFoundError:
        return None
    if not stat.S_ISREG(info.st_mode):
        raise ValueError("destino da geração deve ser arquivo regular")
    return (info.st_dev, info.st_ino, info.st_mode, info.st_size,
            info.st_mtime_ns, info.st_ctime_ns)


def _unchanged(path: Path, expected: tuple[int, ...] | None) -> bool:
    try:
        return _snapshot(path) == expected
    except (OSError, ValueError):
        return False


def publish_generation(staging: Path, destination: Path, names: tuple[str, ...]) -> None:
    """Restore our unchanged replacements; abort on detectable foreign edits.

    Assumes a single writer. Metadata checks are not locks or crash recovery.
    """
    recovery = Path(tempfile.mkdtemp(dir=destination, prefix=".recovery-"))
    backups = set()
    previous = {}
    replaced = []
    published = {}
    retain_recovery = False
    try:
        # Take copies before replacing any destination. Never follow a
        # symbolic link or try to copy a special file as an artifact.
        for name in names:
            target = destination / name
            previous[name] = _snapshot(target)
            if previous[name] is None:
                continue
            shutil.copy2(target, recovery / name)
            if not _unchanged(target, previous[name]):
                raise RuntimeError("Destino alterado durante a preparação da geração")
            backups.add(name)
        if any(not _unchanged(destination / name, previous[name]) for name in names):
            raise RuntimeError("Destino alterado antes da publicação da geração")
        try:
            for name in names:
                target = destination / name
                source = staging / name
                if not _unchanged(target, previous[name]):
                    raise RuntimeError("Destino alterado durante a publicação da geração")
                source_info = _snapshot(source)
                if source_info is None:
                    raise ValueError("artefato temporário ausente")
                os.replace(source, target)
                replaced.append(name)
                # Rename may update ctime. Compare the other fields against
                # the staged file before recording the published metadata.
                current = _snapshot(target)
                if current is None or current[:-1] != source_info[:-1]:
                    raise RuntimeError("Destino alterado após a publicação da geração")
                published[name] = current
            if any(not _unchanged(destination / name, published[name]) for name in names):
                raise RuntimeError("Destino alterado ao concluir a publicação da geração")
        except BaseException as failure:
            # Best effort: even one failed restore must not prevent the
            # remaining files from being restored.
            for name in reversed(replaced):
                try:
                    if name not in published or not _unchanged(
                        destination / name, published[name]
                    ):
                        # A foreign change is not ours to undo. Keep the
                        # backup for explicit reconciliation.
                        retain_recovery = True
                        continue
                    if name in backups:
                        os.replace(recovery / name, destination / name)
                    else:
                        (destination / name).unlink(missing_ok=True)
                except OSError:
                    retain_recovery = True
            if retain_recovery:
                raise RuntimeError(
                    "Falha na recuperação da geração; mantenha a API parada. "
                    f"Cópias restantes em {recovery.name}."
                ) from failure
            raise
    finally:
        if not retain_recovery:
            shutil.rmtree(recovery)
