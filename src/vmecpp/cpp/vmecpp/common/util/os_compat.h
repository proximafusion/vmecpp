// SPDX-FileCopyrightText: 2024-present Proxima Fusion GmbH
// <info@proximafusion.com>
//
// SPDX-License-Identifier: MIT
#ifndef VMECPP_COMMON_UTIL_OS_COMPAT_H_
#define VMECPP_COMMON_UTIL_OS_COMPAT_H_

#ifdef _MSC_VER
#define VMECPP_UNREACHABLE() __assume(0)
#else
#define VMECPP_UNREACHABLE() __builtin_unreachable()
#endif

#endif  // VMECPP_COMMON_UTIL_OS_COMPAT_H_
