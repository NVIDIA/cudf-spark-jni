/*
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "cudf_jni_apis.hpp"
#include "jni_utils.hpp"
#include "nvtx_ranges.hpp"

#include <cudf/io/experimental/parquet_footer.hpp>
#include <cudf/io/parquet_metadata.hpp>
#include <cudf/io/parquet_schema.hpp>
#include <cudf/utilities/span.hpp>

#include <algorithm>
#include <bit>
#include <cstdint>
#include <cstring>
#include <exception>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

namespace cudf_spark_jni {

namespace pq = cudf::io::parquet;

// The native pruner and ParquetFooter.depthFirstNames must produce the same
// UTF-8 lookup key. A missed match can surface as a column of NULLs. Java supplies
// UTF-8 decoding and, when requested, Locale.ROOT lowercasing for non-ASCII names.
// This object, its JNIEnv, and its class reference stay on the calling JNI thread
// for one readAndFilter invocation.
class column_name_normalizer {
 public:
  column_name_normalizer(JNIEnv* env, jclass footer_class, bool const ignore_case)
    : env(env), footer_class(footer_class), ignore_case(ignore_case)
  {
  }

  bool is_case_insensitive() const { return ignore_case; }

  std::string operator()(std::string const& name) const
  {
    if (std::ranges::all_of(name, [](unsigned char ch) { return ch < 0x80; })) {
      return ignore_case ? lowercase_ascii(name) : name;
    }
    return normalize_via_java(name);
  }

 private:
  static std::string lowercase_ascii(std::string name)
  {
    for (auto& ch : name) {
      if (ch >= 'A' && ch <= 'Z') { ch += 'a' - 'A'; }
    }
    return name;
  }

  std::string normalize_via_java(std::string const& name) const
  {
    if (name.size() > std::numeric_limits<jsize>::max()) {
      throw std::invalid_argument("Parquet column name exceeds the maximum Java array length");
    }
    if (normalize_method == nullptr) {
      normalize_method = env->GetStaticMethodID(footer_class, "normalizeColumnName", "([BZ)[B");
      cudf::jni::check_java_exception(env);
    }

    auto const size  = static_cast<jsize>(name.size());
    auto const input = env->NewByteArray(size);
    cudf::jni::check_java_exception(env);
    env->SetByteArrayRegion(input, 0, size, reinterpret_cast<jbyte const*>(name.data()));
    cudf::jni::check_java_exception(env);
    auto const output = static_cast<jbyteArray>(env->CallStaticObjectMethod(
      footer_class, normalize_method, input, static_cast<jboolean>(ignore_case)));
    // DeleteLocalRef is safe even if the Java callback left an exception pending.
    env->DeleteLocalRef(input);
    cudf::jni::check_java_exception(env);

    auto const output_size = env->GetArrayLength(output);
    std::string lower(output_size, '\0');
    env->GetByteArrayRegion(output, 0, output_size, reinterpret_cast<jbyte*>(lower.data()));
    env->DeleteLocalRef(output);
    cudf::jni::check_java_exception(env);
    return lower;
  }

  JNIEnv* const env;
  jclass const footer_class;
  bool const ignore_case;
  // Resolve the callback only when a non-ASCII name needs normalization.
  // This cache is confined to the calling JNI thread, just like env and footer_class.
  mutable jmethodID normalize_method = nullptr;
};

/**
 * Holds a set of "maps" that are used to rewrite various parts of the parquet metadata.
 * Generally each "map" is a gather map that pulls data from an input vector to be placed in
 * an output vector.
 */
struct column_pruning_maps {
  // gather map for pulling out items from the schema
  std::vector<int> schema_map;
  // Each SchemaElement also includes the number of children in it. This allows the vector
  // to be interpreted as a tree flattened depth first. These are the new values for num
  // children after the schema is gathered.
  std::vector<int> schema_num_children;
  // There are several places where a struct is stored only for a leaf column (like a column chunk)
  // This holds the gather map for those cases.
  std::vector<int> chunk_map;
};

/**
 * Pairs Parquet FileMetaData with the file-global row index offset of each
 * row group. The offset for row group i is the cumulative row count of all
 * preceding row groups in the file.
 *
 * When row groups have been filtered by byte range, the offsets are still
 * computed from all original row groups before filtering, so they remain
 * correct even when the footer contains only a subset of the file's row groups.
 */
struct parquet_footer_with_row_group_offsets {
  std::unique_ptr<pq::FileMetaData> meta;
  std::vector<int64_t> row_index_offsets;  // one per row group in meta
};

/**
 * Tags what type of node is expected in the passed down Spark schema. This
 * lets us match the Spark schema to the schema in the Parquet file. Different
 * versions of parquet had different layouts for various nested types.
 */
enum class Tag { VALUE = 0, STRUCT, LIST, MAP };

static int32_t checked_num_children(pq::SchemaElement const& element)
{
  if (element.num_children < 0) {
    throw std::invalid_argument("Negative Parquet schema child count");
  }
  return element.num_children;
}

// The decoded footer stores schema nodes in depth-first order. A deep projection can need to
// skip the same subtree at several levels while checking for ambiguous siblings.
class schema_traversal {
 public:
  explicit schema_traversal(std::vector<pq::SchemaElement> const& elements) : elements(elements) {}

  std::size_t size() const { return elements.size(); }
  pq::SchemaElement const& operator[](std::size_t index) const { return elements[index]; }
  pq::SchemaElement const& at(std::size_t index) const { return elements.at(index); }

  void skip(std::size_t& schema_index, std::size_t& chunk_index) const
  {
    if (subtrees.empty()) {
      scan_subtree(schema_index, chunk_index, false);
    } else {
      auto const& extent = subtrees[schema_index];
      schema_index       = extent.end_index;
      chunk_index += extent.leaf_count;
    }
  }

  // A selected subtree will be visited again after checking its siblings. Build the index
  // only when it contains another branching group and might otherwise be scanned repeatedly.
  void skip_selected(std::size_t& schema_index, std::size_t& chunk_index)
  {
    if (index_attempted) {
      skip(schema_index, chunk_index);
      return;
    }
    auto const start       = schema_index;
    auto const start_chunk = chunk_index;
    if (scan_subtree(schema_index, chunk_index, true)) {
      index_subtrees();
      schema_index = start;
      chunk_index  = start_chunk;
      skip(schema_index, chunk_index);
    }
  }

 private:
  struct subtree_extent {
    uint32_t end_index;
    uint32_t leaf_count;
  };

  // Return true if the scan stopped at a branching descendant. In that case the cursors
  // point inside the subtree, and skip_selected rewinds them before skipping it again.
  bool scan_subtree(std::size_t& schema_index, std::size_t& chunk_index, bool stop_at_branch) const
  {
    auto const start  = schema_index;
    int64_t remaining = 1;
    while (remaining > 0 && schema_index < elements.size()) {
      auto const& element     = elements[schema_index];
      auto const num_children = checked_num_children(element);
      if (stop_at_branch && schema_index != start && num_children > 1) { return true; }
      if (element.type != pq::Type::UNDEFINED) { ++chunk_index; }
      remaining += static_cast<int64_t>(num_children) - 1;
      ++schema_index;
    }
    return false;
  }

  void index_subtrees()
  {
    // At most eight bytes per schema node, allocated once per footer. If the index cannot be
    // built, subsequent skips scan the schema as usual.
    index_attempted = true;
    if (elements.size() > std::numeric_limits<uint32_t>::max()) { return; }

    std::vector<subtree_extent> extents(elements.size());
    for (std::size_t index = elements.size(); index > 0;) {
      --index;
      auto const& node = elements[index];
      if (node.num_children < 0) { return; }
      auto end_index      = static_cast<uint32_t>(index + 1);
      uint32_t leaf_count = node.type != pq::Type::UNDEFINED ? 1 : 0;
      // Children already have extents, so this visits each immediate child once.
      for (int32_t child = 0; child < node.num_children; ++child) {
        if (end_index >= elements.size()) { return; }
        auto const& extent = extents[end_index];
        end_index          = extent.end_index;
        leaf_count += extent.leaf_count;
      }
      extents[index] = {end_index, leaf_count};
    }
    subtrees = std::move(extents);
  }

  std::vector<pq::SchemaElement> const& elements;
  std::vector<subtree_extent> subtrees;
  bool index_attempted = false;
};

/**
 * Prune columns using the requested schema in depth-first order. The result must preserve
 * every candidate needed by the caller's schema resolution. If a requested name is ambiguous,
 * keep the original column metadata so Spark can report the duplicate field.
 */
class column_pruner {
 public:
  /**
   * Create pruning filter from a depth first flattened tree of names and num_children.
   * The root entry is not included in names or in num_children, but parent_num_children
   * should hold how many entries there are in it.
   */
  column_pruner(std::vector<std::string> const& names,
                std::vector<int> const& num_children,
                std::vector<Tag> const& tags,
                int const parent_num_children)
    : children(), tag(Tag::STRUCT)
  {
    add_depth_first(names, num_children, tags, parent_num_children);
  }

  explicit column_pruner(Tag const in_tag) : children(), tag(in_tag) {}

  column_pruner() : children(), tag(Tag::STRUCT) {}

  /**
   * Build column pruning maps, or leave the footer's columns intact if the projection is
   * ambiguous. The caller can then resolve the original schema using Spark's rules.
   */
  std::optional<column_pruning_maps> filter_schema(
    std::vector<pq::SchemaElement> const& schema,
    column_name_normalizer const& normalize_name) const
  {
    SRJ_FUNC_RANGE();

    // These are the outputs of the computation.
    std::vector<int> chunk_map;
    std::vector<int> schema_map;
    std::vector<int> schema_num_children;
    std::size_t current_input_schema_index = 0;
    std::size_t next_input_chunk_index     = 0;

    schema_traversal traversal(schema);
    try {
      filter_schema(traversal,
                    normalize_name,
                    current_input_schema_index,
                    next_input_chunk_index,
                    chunk_map,
                    schema_map,
                    schema_num_children);
    } catch (ambiguous_field const&) {
      return std::nullopt;
    }

    return column_pruning_maps{
      std::move(schema_map), std::move(schema_num_children), std::move(chunk_map)};
  }

 private:
  // This can unwind from any depth and is handled by the public filter_schema overload.
  struct ambiguous_field : std::exception {
    char const* what() const noexcept override { return "Ambiguous Parquet field"; }
  };

  struct child_selection {
    column_pruner const* pruner;
    std::size_t schema_index;
    std::size_t chunk_index;
  };

  std::vector<child_selection> collect_unambiguous_children(
    schema_traversal& schema,
    column_name_normalizer const& normalize_name,
    int num_children,
    std::size_t& schema_index,
    std::size_t& chunk_index) const
  {
    std::vector<child_selection> selections;
    std::unordered_set<column_pruner const*> seen;
    bool const single_request = children.size() == 1;
    for (int child = 0; child < num_children && schema_index < schema.size(); ++child) {
      auto const found = children.empty()
                           ? children.end()
                           : children.find(normalize_name(schema[schema_index].name));
      if (found == children.end()) {
        schema.skip(schema_index, chunk_index);
        continue;
      }

      auto const* pruner   = &found->second;
      bool const duplicate = single_request ? !selections.empty() : !seen.insert(pruner).second;
      if (duplicate) { throw ambiguous_field{}; }
      selections.push_back({pruner, schema_index, chunk_index});
      schema.skip_selected(schema_index, chunk_index);
    }
    return selections;
  }

  /**
   * filter_schema, but specific to Tag::STRUCT.
   */
  void filter_schema_struct(schema_traversal& schema,
                            column_name_normalizer const& normalize_name,
                            std::size_t& current_input_schema_index,
                            std::size_t& next_input_chunk_index,
                            std::vector<int>& chunk_map,
                            std::vector<int>& schema_map,
                            std::vector<int>& schema_num_children) const
  {
    auto const& struct_schema_item = schema.at(current_input_schema_index);
    if (struct_schema_item.type != pq::Type::UNDEFINED) {
      throw std::invalid_argument("Found a leaf node, but expected to find a struct");
    }

    auto const num_children = checked_num_children(struct_schema_item);

    // Reserve the struct's position in the pruned schema before adding its children.
    auto const struct_map_position = schema_map.size();
    schema_map.push_back(current_input_schema_index++);
    schema_num_children.push_back(0);

    auto prune_child = [&](column_pruner const& child) {
      auto const before_child_size = schema_map.size();
      child.filter_schema(schema,
                          normalize_name,
                          current_input_schema_index,
                          next_input_chunk_index,
                          chunk_map,
                          schema_map,
                          schema_num_children);
      if (schema_map.size() > before_child_size) { ++schema_num_children[struct_map_position]; }
    };

    if (normalize_name.is_case_insensitive() && num_children > 1) {
      // Spark checks sibling ambiguity before resolving any children.
      auto const selections = collect_unambiguous_children(
        schema, normalize_name, num_children, current_input_schema_index, next_input_chunk_index);
      auto const end_schema_index = current_input_schema_index;
      auto const end_chunk_index  = next_input_chunk_index;
      for (auto const& selection : selections) {
        current_input_schema_index = selection.schema_index;
        next_input_chunk_index     = selection.chunk_index;
        prune_child(*selection.pruner);
      }
      current_input_schema_index = end_schema_index;
      next_input_chunk_index     = end_chunk_index;
    } else {
      for (int child = 0; child < num_children && current_input_schema_index < schema.size();
           ++child) {
        auto const found =
          children.empty() ? children.end()
                           : children.find(normalize_name(schema[current_input_schema_index].name));
        if (found == children.end()) {
          schema.skip(current_input_schema_index, next_input_chunk_index);
        } else {
          prune_child(found->second);
        }
      }
    }

    if (schema_num_children[struct_map_position] == 0) {
      schema_map.pop_back();
      schema_num_children.pop_back();
    }
  }

  /**
   * filter_schema, but specific to Tag::VALUE.
   */
  void filter_schema_value(schema_traversal& schema,
                           std::size_t& current_input_schema_index,
                           std::size_t& next_input_chunk_index,
                           std::vector<int>& chunk_map,
                           std::vector<int>& schema_map,
                           std::vector<int>& schema_num_children) const
  {
    auto schema_item = schema.at(current_input_schema_index);
    bool is_leaf     = schema_item.type != pq::Type::UNDEFINED;
    if (!is_leaf) { throw std::runtime_error("found a non-leaf entry when reading a leaf value"); }
    if (checked_num_children(schema_item) != 0) {
      throw std::runtime_error("found an entry with children when reading a leaf value");
    }
    schema_map.push_back(current_input_schema_index);
    schema_num_children.push_back(0);
    ++current_input_schema_index;
    chunk_map.push_back(next_input_chunk_index);
    ++next_input_chunk_index;
  }

  /**
   * filter_schema, but specific to Tag::LIST.
   */
  void filter_schema_list(schema_traversal& schema,
                          column_name_normalizer const& normalize_name,
                          std::size_t& current_input_schema_index,
                          std::size_t& next_input_chunk_index,
                          std::vector<int>& chunk_map,
                          std::vector<int>& schema_map,
                          std::vector<int>& schema_num_children) const
  {
    // By convention with the java code the child is always called "element"...
    auto found = children.at("element");
    // A list starts out as a group element(not leaf) with a ConvertedType that is a LIST
    // Under it will be a repeated element
    auto list_schema_item = schema.at(current_input_schema_index);
    std::string list_name = list_schema_item.name;
    bool is_group         = list_schema_item.type == pq::Type::UNDEFINED;

    // Rules for how to parse lists from the parquet format docs
    // 1. If the repeated field is not a group, then its type is the element type and elements are
    // required.
    // 2. If the repeated field is a group with multiple fields, then its type is the element type
    // and elements are required.
    // 3. If the repeated field is a group with one field and is named either array or uses the
    // LIST-annotated group's name
    //    with _tuple appended then the repeated type is the element type and elements are required.
    // 4. Otherwise, the repeated field's type is the element type with the repeated field's
    // repetition.
    if (!is_group) {
      // cudf defaults an absent repetition_type to REQUIRED (0), never REPEATED, so this bare
      // != REPEATED test is equivalent to the old "!__isset.repetition_type || != REPEATED" guard.
      if (list_schema_item.repetition_type != pq::FieldRepetitionType::REPEATED) {
        throw std::runtime_error("expected list item to be repeating");
      }
      return filter_schema_value(schema,
                                 current_input_schema_index,
                                 next_input_chunk_index,
                                 chunk_map,
                                 schema_map,
                                 schema_num_children);
    }
    auto num_list_children = checked_num_children(list_schema_item);
    if (num_list_children > 1) {
      if (list_schema_item.repetition_type != pq::FieldRepetitionType::REPEATED) {
        throw std::runtime_error("expected list item to be repeating");
      }
      return found.filter_schema(schema,
                                 normalize_name,
                                 current_input_schema_index,
                                 next_input_chunk_index,
                                 chunk_map,
                                 schema_map,
                                 schema_num_children);
    }
    if (num_list_children != 1) {
      throw std::runtime_error("the structure of the outer list group is not standard");
    }

    // Now that the top level group looks good add it into the maps, and then start to look at the
    // children
    schema_map.push_back(current_input_schema_index);
    schema_num_children.push_back(1);
    ++current_input_schema_index;

    auto repeated_field_schema_item = schema.at(current_input_schema_index);
    if (repeated_field_schema_item.repetition_type != pq::FieldRepetitionType::REPEATED) {
      throw std::runtime_error("the structure of the list's child is not standard (non repeating)");
    }

    bool repeated_field_is_group    = repeated_field_schema_item.type == pq::Type::UNDEFINED;
    int repeated_field_num_children = checked_num_children(repeated_field_schema_item);
    std::string repeated_field_name = repeated_field_schema_item.name;
    if (repeated_field_is_group && repeated_field_num_children == 1 &&
        repeated_field_name != "array" && repeated_field_name != (list_name + "_tuple")) {
      // This is the "standard" format where there are two groups and then a child under the the
      // second group that holds the data. so add in the middle repeated group to the map
      schema_map.push_back(current_input_schema_index);
      schema_num_children.push_back(1);
      ++current_input_schema_index;

      // And let the child filter itself.
      found.filter_schema(schema,
                          normalize_name,
                          current_input_schema_index,
                          next_input_chunk_index,
                          chunk_map,
                          schema_map,
                          schema_num_children);
    } else {
      // This is for an older format that is some times used where it is just two levels
      found.filter_schema(schema,
                          normalize_name,
                          current_input_schema_index,
                          next_input_chunk_index,
                          chunk_map,
                          schema_map,
                          schema_num_children);
    }
  }

  /**
   * filter_schema, but specific to Tag::MAP.
   */
  void filter_schema_map(schema_traversal& schema,
                         column_name_normalizer const& normalize_name,
                         std::size_t& current_input_schema_index,
                         std::size_t& next_input_chunk_index,
                         std::vector<int>& chunk_map,
                         std::vector<int>& schema_map,
                         std::vector<int>& schema_num_children) const
  {
    // By convention with the java code the children are always called "key" and "value"...
    auto key_found       = children.at("key");
    auto value_found     = children.at("value");
    auto map_schema_item = schema.at(current_input_schema_index);

    // Maps are two levels. An outer group that has a ConvertedType of MAP or MAP_KEY_VALUE
    // and then an inner group that has two fields a key (that is required) and a value, that is
    // optional.

    bool is_map_group = map_schema_item.type == pq::Type::UNDEFINED;
    if (!is_map_group) {
      throw std::runtime_error("expected a map item, but found a single value");
    }
    if (!map_schema_item.converted_type.has_value() ||
        (map_schema_item.converted_type != pq::ConvertedType::MAP &&
         map_schema_item.converted_type != pq::ConvertedType::MAP_KEY_VALUE)) {
      throw std::runtime_error("expected a map type, but it was not found.");
    }
    if (checked_num_children(map_schema_item) != 1) {
      throw std::runtime_error("the structure of the outer map group is not standard");
    }

    // The outer group looks good so lets add it in.
    schema_map.push_back(current_input_schema_index);
    schema_num_children.push_back(1);
    ++current_input_schema_index;

    // Now lets look at the repeated child.
    auto repeated_field_schema_item = schema.at(current_input_schema_index);
    // An absent repetition_type defaults to REQUIRED (not REPEATED), so this bare check suffices.
    if (repeated_field_schema_item.repetition_type != pq::FieldRepetitionType::REPEATED) {
      throw std::runtime_error("found non repeating map child");
    }

    int repeated_field_num_children = checked_num_children(repeated_field_schema_item);

    if (repeated_field_num_children != 1 && repeated_field_num_children != 2) {
      throw std::runtime_error("found map with wrong number of children");
    }

    schema_map.push_back(current_input_schema_index);
    schema_num_children.push_back(repeated_field_num_children);
    ++current_input_schema_index;

    // Process the key...
    key_found.filter_schema(schema,
                            normalize_name,
                            current_input_schema_index,
                            next_input_chunk_index,
                            chunk_map,
                            schema_map,
                            schema_num_children);
    if (repeated_field_num_children == 2) {
      // Process the value...
      value_found.filter_schema(schema,
                                normalize_name,
                                current_input_schema_index,
                                next_input_chunk_index,
                                chunk_map,
                                schema_map,
                                schema_num_children);
    }
  }

  /**
   * Recursive method to parse and update the maps to filter out columns in the schema and chunks.
   * Each column_pruner is responsible to parse out from schema what it holds and skip anything
   * that does not match. chunk_map, schema_map, and schema_num_children are the final outputs.
   * current_input_schema_index and next_input_chunk_index are also outputs but are state that is
   * passed to each child and returned when it consumes something.
   */
  void filter_schema(schema_traversal& schema,
                     column_name_normalizer const& normalize_name,
                     std::size_t& current_input_schema_index,
                     std::size_t& next_input_chunk_index,
                     std::vector<int>& chunk_map,
                     std::vector<int>& schema_map,
                     std::vector<int>& schema_num_children) const
  {
    switch (tag) {
      case Tag::STRUCT:
        filter_schema_struct(schema,
                             normalize_name,
                             current_input_schema_index,
                             next_input_chunk_index,
                             chunk_map,
                             schema_map,
                             schema_num_children);
        break;
      case Tag::VALUE:
        filter_schema_value(schema,
                            current_input_schema_index,
                            next_input_chunk_index,
                            chunk_map,
                            schema_map,
                            schema_num_children);
        break;
      case Tag::LIST:
        filter_schema_list(schema,
                           normalize_name,
                           current_input_schema_index,
                           next_input_chunk_index,
                           chunk_map,
                           schema_map,
                           schema_num_children);
        break;
      case Tag::MAP:
        filter_schema_map(schema,
                          normalize_name,
                          current_input_schema_index,
                          next_input_chunk_index,
                          chunk_map,
                          schema_map,
                          schema_num_children);
        break;
      default:
        throw std::runtime_error(std::string("INTERNAL ERROR UNEXPECTED TAG FOUND ") +
                                 std::to_string(static_cast<int>(tag)));
    }
  }

  /**
   * Do a depth first traversal to build up column_pruner into a tree that matches the schema we
   * want to filter using.
   */
  void add_depth_first(std::vector<std::string> const& names,
                       std::vector<int> const& num_children,
                       std::vector<Tag> const& tags,
                       int parent_num_children)
  {
    SRJ_FUNC_RANGE();
    if (parent_num_children == 0) {
      // There is no point in doing more the tree is empty, and it lets us avoid some corner cases
      // in the code below
      return;
    }
    auto num = names.size();
    std::vector<column_pruner*> tree_stack;
    std::vector<int> num_children_stack;
    tree_stack.push_back(this);
    num_children_stack.push_back(parent_num_children);
    for (uint64_t i = 0; i < num; ++i) {
      auto name  = names[i];
      auto num_c = num_children[i];
      auto t     = tags[i];
      tree_stack.back()->children.try_emplace(name, t);
      if (num_c > 0) {
        tree_stack.push_back(&tree_stack.back()->children[name]);
        num_children_stack.push_back(num_c);
        continue;
      }

      // go back up the stack/tree removing children until we hit one with more children
      do {
        int parent_children_left = num_children_stack.back() - 1;
        if (parent_children_left > 0) {
          num_children_stack.back() = parent_children_left;
          break;
        }

        tree_stack.pop_back();
        num_children_stack.pop_back();
      } while (tree_stack.size() > 0);
    }

    if (tree_stack.size() != 0 || num_children_stack.size() != 0) {
      throw std::invalid_argument("DIDN'T CONSUME EVERYTHING...");
    }
  }

  std::map<std::string, column_pruner> children;
  Tag tag;
};

static bool invalid_file_offset(long start_index, long pre_start_index, long pre_compressed_size)
{
  bool invalid = false;
  // checking the first rowGroup
  if (pre_start_index == 0 && start_index != 4) {
    invalid = true;
    return invalid;
  }

  // calculate start index for other blocks
  int64_t min_start_index = pre_start_index + pre_compressed_size;
  if (start_index < min_start_index) {
    // a bad offset detected, try first column's offset
    // can not use minStartIndex in case of padding
    invalid = true;
  }

  return invalid;
}

static int64_t get_offset(pq::ColumnChunk const& column_chunk)
{
  auto md        = column_chunk.meta_data;
  int64_t offset = md.data_page_offset;
  // A real dictionary_page_offset is >= 4 (offset 0 holds the PAR1 magic), so 0 means unset.
  if (md.dictionary_page_offset != 0 && offset > md.dictionary_page_offset) {
    offset = md.dictionary_page_offset;
  }
  return offset;
}

/**
 * A collection of row groups paired with their file-global row index offsets.
 *
 * When produced by filter_groups, the offsets are computed from all original
 * row groups before byte-range filtering, so they remain correct even when
 * only a subset survives.
 */
struct row_groups {
  std::vector<pq::RowGroup> groups;
  std::vector<int64_t> row_index_offsets;
};

static row_groups filter_groups(pq::FileMetaData const& meta,
                                int64_t part_offset,
                                int64_t part_length)
{
  SRJ_FUNC_RANGE();
  // This is based off of the java parquet_mr code to find the groups in a range...
  auto num_row_groups             = meta.row_groups.size();
  int64_t pre_start_index         = 0;
  int64_t pre_compressed_size     = 0;
  bool first_column_with_metadata = true;
  if (num_row_groups > 0) {
    // A real data_page_offset is >= 4, and cudf's meta_data is non-optional, so a value of 0
    // means the source footer carried no inline column metadata for the first column.
    first_column_with_metadata = meta.row_groups[0].columns[0].meta_data.data_page_offset != 0;
  }

  row_groups result;
  int64_t cumulative_rows = 0;
  for (uint64_t rg_i = 0; rg_i < num_row_groups; ++rg_i) {
    pq::RowGroup const& row_group = meta.row_groups[rg_i];
    int64_t total_size            = 0;
    int64_t start_index;
    auto column_chunk = row_group.columns[0];
    if (first_column_with_metadata) {
      start_index = get_offset(column_chunk);
    } else {
      // the file_offset of first block always holds the truth, while other blocks don't :
      // see PARQUET-2078 for details
      start_index = row_group.file_offset.value_or(0);
      if (invalid_file_offset(start_index, pre_start_index, pre_compressed_size)) {
        // first row group's offset is always 4, else
        // use minStartIndex(imprecise in case of padding, but good enough for filtering)
        start_index = (pre_start_index == 0) ? 4 : pre_start_index + pre_compressed_size;
      }
      // Absent total_compressed_size defaults to 0, matching the on-disk footer's zero-init.
      pre_start_index     = start_index;
      pre_compressed_size = row_group.total_compressed_size.value_or(0);
    }
    if (row_group.total_compressed_size.has_value()) {
      total_size = row_group.total_compressed_size.value();
    } else {
      auto num_columns = row_group.columns.size();
      for (uint64_t cc_i = 0; cc_i < num_columns; ++cc_i) {
        pq::ColumnChunk const& col = row_group.columns[cc_i];
        total_size += col.meta_data.total_compressed_size;
      }
    }

    int64_t mid_point = start_index + total_size / 2;
    if (mid_point >= part_offset && mid_point < (part_offset + part_length)) {
      result.groups.push_back(row_group);
      result.row_index_offsets.push_back(cumulative_rows);
    }
    cumulative_rows += row_group.num_rows;
  }
  return result;
}

void filter_columns(std::vector<pq::RowGroup>& groups, std::vector<int>& chunk_filter)
{
  SRJ_FUNC_RANGE();
  for (auto group_it = groups.begin(); group_it != groups.end(); ++group_it) {
    std::vector<pq::ColumnChunk> new_chunks;
    new_chunks.reserve(chunk_filter.size());
    for (auto it = chunk_filter.begin(); it != chunk_filter.end(); ++it) {
      new_chunks.push_back(group_it->columns[*it]);
    }
    group_it->columns = std::move(new_chunks);
  }
}

}  // namespace cudf_spark_jni

extern "C" {

JNIEXPORT long JNICALL
Java_com_nvidia_spark_rapids_jni_ParquetFooter_readAndFilter(JNIEnv* env,
                                                             jclass footer_class,
                                                             jlong buffer,
                                                             jlong buffer_length,
                                                             jlong part_offset,
                                                             jlong part_length,
                                                             jobjectArray filter_col_names,
                                                             jintArray num_children,
                                                             jintArray tags,
                                                             jint parent_num_children,
                                                             jboolean ignore_case)
{
  SRJ_FUNC_RANGE();
  JNI_TRY
  {
    if (buffer_length < 0) { throw std::invalid_argument("buffer_length must not be negative"); }
    std::size_t len = static_cast<std::size_t>(buffer_length);
    // We don't support encrypted parquet...
    // Parse leniently (thrift_mismatch_policy::COMPAT): skip a known field whose wire type does
    // not match cudf's schema (footer forward-compat) rather than rejecting real files that use it.
    auto meta = std::make_unique<cudf_spark_jni::pq::FileMetaData>(
      cudf::io::parquet::experimental::read_parquet_footer_bytes(
        std::span<uint8_t const>(std::bit_cast<uint8_t const*>(buffer), len),
        cudf::io::parquet::experimental::thrift_mismatch_policy::COMPAT));

    // cuDF's native_jstringArray converts requested names from JNI modified UTF-8 to UTF-8.
    cudf::jni::native_jstringArray n_filter_col_names(env, filter_col_names);
    cudf::jni::native_jintArray n_num_children(env, num_children);
    cudf::jni::native_jintArray n_tags(env, tags);

    std::vector<cudf_spark_jni::Tag> tags(n_tags.size());
    for (int i = 0; i < n_tags.size(); i++) {
      tags[i] = static_cast<cudf_spark_jni::Tag>(n_tags[i]);
    }

    cudf_spark_jni::column_pruner pruner(n_filter_col_names.as_cpp_vector(),
                                         std::vector(n_num_children.begin(), n_num_children.end()),
                                         tags,
                                         parent_num_children);
    cudf_spark_jni::column_name_normalizer normalize_name(env, footer_class, ignore_case);
    auto filter = pruner.filter_schema(meta->schema, normalize_name);

    if (filter) {
      std::size_t new_schema_size = filter->schema_map.size();
      std::vector<cudf_spark_jni::pq::SchemaElement> new_schema(new_schema_size);
      for (std::size_t i = 0; i < new_schema_size; ++i) {
        int orig_index             = filter->schema_map[i];
        int new_num_children       = filter->schema_num_children[i];
        new_schema[i]              = meta->schema[orig_index];
        new_schema[i].num_children = new_num_children;
      }
      meta->schema = std::move(new_schema);
      if (meta->column_orders.has_value()) {
        std::vector<cudf_spark_jni::pq::ColumnOrder> new_order;
        for (auto it = filter->chunk_map.begin(); it != filter->chunk_map.end(); ++it) {
          new_order.push_back((*meta->column_orders)[*it]);
        }
        meta->column_orders = std::move(new_order);
      }
    }
    // Build the footer wrapper that pairs metadata with row index offsets.
    auto footer  = std::make_unique<cudf_spark_jni::parquet_footer_with_row_group_offsets>();
    footer->meta = std::move(meta);

    // Filter row groups by byte range and compute file-global row index offsets.
    if (part_length >= 0) {
      auto filtered = cudf_spark_jni::filter_groups(*footer->meta, part_offset, part_length);
      footer->meta->row_groups  = std::move(filtered.groups);
      footer->row_index_offsets = std::move(filtered.row_index_offsets);
    } else {
      // No byte-range filtering — offsets are just cumulative row counts.
      int64_t cumulative = 0;
      for (auto const& rg : footer->meta->row_groups) {
        footer->row_index_offsets.push_back(cumulative);
        cumulative += rg.num_rows;
      }
    }
    if (filter) { cudf_spark_jni::filter_columns(footer->meta->row_groups, filter->chunk_map); }

    return cudf::jni::release_as_jlong(footer);
  }
  JNI_CATCH(env, 0);
}

JNIEXPORT void JNICALL Java_com_nvidia_spark_rapids_jni_ParquetFooter_close(JNIEnv* env,
                                                                            jclass,
                                                                            jlong handle)
{
  JNI_TRY { cudf::jni::safe_delete<cudf_spark_jni::parquet_footer_with_row_group_offsets>(handle); }
  JNI_CATCH(env, );
}

JNIEXPORT jlong JNICALL Java_com_nvidia_spark_rapids_jni_ParquetFooter_getNumRows(JNIEnv* env,
                                                                                  jclass,
                                                                                  jlong handle)
{
  JNI_TRY
  {
    auto* footer = std::bit_cast<cudf_spark_jni::parquet_footer_with_row_group_offsets*>(handle);
    long ret     = 0;
    for (auto it = footer->meta->row_groups.begin(); it != footer->meta->row_groups.end(); ++it) {
      ret = ret + it->num_rows;
    }
    return ret;
  }
  JNI_CATCH(env, -1);
}

JNIEXPORT jlong JNICALL Java_com_nvidia_spark_rapids_jni_ParquetFooter_getNumColumns(JNIEnv* env,
                                                                                     jclass,
                                                                                     jlong handle)
{
  JNI_TRY
  {
    auto* footer = std::bit_cast<cudf_spark_jni::parquet_footer_with_row_group_offsets*>(handle);
    int ret      = 0;
    if (footer->meta->schema.size() > 0) { ret = footer->meta->schema[0].num_children; }
    return ret;
  }
  JNI_CATCH(env, -1);
}

JNIEXPORT jobject JNICALL Java_com_nvidia_spark_rapids_jni_ParquetFooter_serializeThriftFile(
  JNIEnv* env, jclass, jlong handle, jobject host_memory_allocator)
{
  SRJ_FUNC_RANGE();
  JNI_TRY
  {
    auto* footer = std::bit_cast<cudf_spark_jni::parquet_footer_with_row_group_offsets*>(handle);
    // cudf's writer always emits an inline ColumnChunk.meta_data (the field is non-optional), so a
    // chunk whose source footer omitted it (PARQUET-2078) round-trips with a default-valued
    // meta_data instead of staying absent; downstream readers must locate those columns via the
    // preserved RowGroup.file_offset, not this fabricated inline metadata.
    std::vector<uint8_t> serialized =
      cudf::io::parquet::experimental::write_parquet_footer_bytes(*footer->meta);
    uint8_t* buf_ptr  = serialized.data();
    uint32_t buf_size = static_cast<uint32_t>(serialized.size());

    // 12 extra is for the MAGIC footer length MAGIC framing
    jobject ret = cudf::jni::allocate_host_buffer(env, buf_size + 12, false, host_memory_allocator);
    uint8_t* ret_addr = std::bit_cast<uint8_t*>(cudf::jni::get_host_buffer_address(env, ret));
    ret_addr[0]       = 'P';
    ret_addr[1]       = 'A';
    ret_addr[2]       = 'R';
    ret_addr[3]       = '1';
    std::memcpy(ret_addr + 4, buf_ptr, buf_size);
    uint8_t* after = ret_addr + buf_size + 4;
    after[0]       = static_cast<uint8_t>(0xFF & buf_size);
    after[1]       = static_cast<uint8_t>(0xFF & (buf_size >> 8));
    after[2]       = static_cast<uint8_t>(0xFF & (buf_size >> 16));
    after[3]       = static_cast<uint8_t>(0xFF & (buf_size >> 24));
    after[4]       = 'P';
    after[5]       = 'A';
    after[6]       = 'R';
    after[7]       = '1';
    return ret;
  }
  JNI_CATCH(env, nullptr);
}

JNIEXPORT jlongArray JNICALL
Java_com_nvidia_spark_rapids_jni_ParquetFooter_getRowIndexOffsets(JNIEnv* env, jclass, jlong handle)
{
  JNI_TRY
  {
    auto* footer = std::bit_cast<cudf_spark_jni::parquet_footer_with_row_group_offsets*>(handle);
    auto const& offsets = footer->row_index_offsets;
    cudf::jni::native_jlongArray result(
      env, std::bit_cast<jlong const*>(offsets.data()), static_cast<int>(offsets.size()));
    return result.get_jArray();
  }
  JNI_CATCH(env, nullptr);
}
}
