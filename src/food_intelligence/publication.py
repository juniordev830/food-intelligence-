"""Publicação local com restauração de arquivos em caso de falha."""

from __future__ import annotations

import os
import shutil
import stat
import tempfile
from pathlib import Path


def publish_generation(staging: Path, destination: Path, names: tuple[str, ...]) -> None:
    """Restore replaced files on publication failure; assumes a single writer."""
    recovery = Path(tempfile.mkdtemp(dir=destination, prefix=".recovery-"))
    backups = set()
    replaced = []
    retain_recovery = False
    try:
        # Take copies before replacing any destination. Never follow a
        # symbolic link or try to copy a special file as an artifact.
        for name in names:
            target = destination / name
            try:
                info = target.lstat()
            except FileNotFoundError:
                continue
            if not stat.S_ISREG(info.st_mode):
                raise ValueError("destino da geração deve ser arquivo regular")
            shutil.copy2(target, recovery / name)
            backups.add(name)
        try:
            for name in names:
                os.replace(staging / name, destination / name)
                replaced.append(name)
        except BaseException as failure:
            # Best effort: even one failed restore must not prevent the
            # remaining files from being restored.
            for name in reversed(replaced):
                try:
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
