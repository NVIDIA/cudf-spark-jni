/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "definitions.hpp"

#include <cudf/column/column_device_view.cuh>
#include <cudf/column/column_factories.hpp>
#include <cudf/dictionary/encode.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/strings/case.hpp>
#include <cudf/strings/find.hpp>
#include <cudf/strings/strip.hpp>

#include <rmm/exec_policy.hpp>

#include <thrust/tabulate.h>

#include <cudf_spark/dictionary_strings.hpp>

namespace cudf_spark_jni {
namespace {
using resource = cuda::mr::device_resource_ref;
using cudf::column_view, cudf::size_type, cudf::string_scalar, cudf::type_id;
using dict = cudf::dictionary_column_view;
using cuda::stream_ref;
using pattern    = string_scalar const&;
using projection = dictionary_string_result;
using result     = std::unique_ptr<cudf::column>;

void validate_key_type(dict const& d)
{
  JNI_EXPECTS(d.parent().num_children() == 0 || d.keys_type().id() == type_id::STRING,
              "Expected STRING dictionary keys");
}

bool has_keys(dict const& d)
{
  JNI_EXPECTS(d.keys_size() || d.size() == d.null_count(), "Missing dictionary keys");
  return d.keys_size() != 0;
}

// decode applies the parent offset to the indices head. Fold any independent child slice into it.
column_view with_keys(dict const& d, column_view keys)
{
  auto const i    = d.indices();
  auto const data = i.head<int8_t>() + i.offset() * cudf::size_of(i.type());
  column_view child{i.type(), i.size(), data, nullptr, 0};
  return {
    d.parent().type(), d.size(), nullptr, d.null_mask(), d.null_count(), d.offset(), {child, keys}};
}

projection transform(dict const& d, size_type limit, stream_ref stream, resource mr, auto op)
{
  validate_key_type(d);
  result storage;
  if (d.is_empty()) {
    storage = cudf::make_empty_column(type_id::STRING);
  } else if (!has_keys(d)) {
    storage = cudf::make_column_from_scalar(string_scalar{"", false, stream}, d.size(), stream, mr);
  } else if (d.keys_size() <= limit) {
    storage = op(d.keys(), stream, mr);
    return {with_keys(d, storage->view()), std::move(storage)};
  } else {
    auto flat = cudf::dictionary::decode(with_keys(d, d.keys()), stream);
    storage   = op(flat->view(), stream, mr);
  }
  return {storage->view(), std::move(storage)};
}

using predicate = result(cudf::strings_column_view const&,
                         pattern,
                         stream_ref,
                         cudf::memory_resources);

result gather(dict const& d, pattern target, stream_ref stream, resource mr, predicate op)
{
  validate_key_type(d);
  if (d.is_empty()) { return cudf::make_empty_column(type_id::BOOL8); }

  auto const keyed = has_keys(d);
  // Validate the target ourselves when we skip the cuDF lookup.
  if (!keyed) { JNI_EXPECTS(target.is_valid(stream), "Parameter target must be valid."); }
  auto const lookup =
    keyed ? op(d.keys(), target, stream, cudf::get_current_device_resource_ref()) : nullptr;
  auto mask = cudf::copy_bitmask(d.parent(), stream, mr);
  auto out  = cudf::make_numeric_column(
    cudf::data_type{type_id::BOOL8}, d.size(), std::move(mask), d.null_count(), stream, mr);
  if (!lookup) { return out; }
  auto const input  = cudf::column_device_view::create(d.parent(), stream);
  auto const values = lookup->view().data<bool>();
  auto const data   = out->mutable_view().data<bool>();
  thrust::tabulate(rmm::exec_policy_nosync(stream, mr),
                   data,
                   data + d.size(),
                   [col = *input, values] __device__(size_type row) {
                     return col.is_valid(row) &&
                            values[col.element<cudf::dictionary32>(row).value()];
                   });
  return out;
}
}  // namespace

projection dictionary_to_upper(dict const& d, size_type limit, stream_ref stream, resource mr)
{
  return transform(d, limit, stream, mr, cudf::strings::to_upper);
}

projection dictionary_to_lower(dict const& d, size_type limit, stream_ref stream, resource mr)
{
  return transform(d, limit, stream, mr, cudf::strings::to_lower);
}

projection dictionary_trim(dict const& d, size_type limit, stream_ref stream, resource mr)
{
  return transform(d, limit, stream, mr, [](column_view v, auto s, auto r) {
    return cudf::strings::strip(
      v, cudf::strings::side_type::BOTH, cudf::string_scalar{"", true, s}, s, r);
  });
}

result dictionary_starts_with(dict const& d, pattern target, stream_ref stream, resource mr)
{
  return gather(d, target, stream, mr, cudf::strings::starts_with);
}

result dictionary_ends_with(dict const& d, pattern target, stream_ref stream, resource mr)
{
  return gather(d, target, stream, mr, cudf::strings::ends_with);
}

result dictionary_contains(dict const& d, pattern target, stream_ref stream, resource mr)
{
  return gather(d, target, stream, mr, cudf::strings::contains);
}

}  // namespace cudf_spark_jni
