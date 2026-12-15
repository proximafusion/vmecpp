# SPDX-FileCopyrightText: 2024-present Proxima Fusion GmbH <info@proximafusion.com>
#
# SPDX-License-Identifier: MIT
"""Under a CUDA build (VMECPP_USE_CUDA), a test that hits one of the build's explicit
refusals (lasym, lforbal, or the VmecModel iteration API) is reported as skipped with
that refusal as the reason."""

import pytest

import vmecpp

_REFUSAL = "without VMECPP_USE_CUDA"


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    report = outcome.get_result()
    if call.excinfo is None or not report.failed or not vmecpp.has_cuda():
        return
    message = str(call.excinfo.value)
    if _REFUSAL in message:
        reason = next(line for line in message.splitlines() if _REFUSAL in line)
        report.outcome = "skipped"
        report.longrepr = (str(item.path), item.location[1] or 0, reason.strip())
