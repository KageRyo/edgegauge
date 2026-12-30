"""The file checks that run before ONNX Runtime sees an uploaded model."""

import builders as b
import pytest
from onnx import AttributeProto, TensorProto, helper

from edgegauge.errors import EdgeGaugeError
from edgegauge.inspect_model import inspect_model


@pytest.fixture
def inspect(tmp_path):
    def run(content):
        path = tmp_path / "model.onnx"
        path.write_bytes(content if isinstance(content, bytes) else content.SerializeToString())
        return inspect_model(path)

    return run


def refused(inspect, content):
    with pytest.raises(EdgeGaugeError) as caught:
        inspect(content)
    return caught.value.code


def test_reads_the_signature(inspect):
    info = inspect(b.tokens())
    assert info["inputs"] == [{"name": "ids", "dtype": "int64", "shape": ["batch", "sequence"]}]
    assert info["outputs"] == [{"name": "y", "dtype": "float32", "shape": ["batch", "sequence", 4]}]
    assert info["opsets"] == {"ai.onnx": 17}
    assert info["operators"] == {"Gather": 1}


def test_unnamed_dimensions_get_a_usable_name(inspect):
    assert inspect(b.linear((None, 4)))["inputs"][0]["shape"] == ["x:0", 4]


def test_constants_listed_as_inputs_are_not_inputs(inspect):
    model = b.linear()
    model.graph.input.append(b.value("factor", b.FLOAT, []))
    assert [i["name"] for i in inspect(model)["inputs"]] == ["x"]


@pytest.mark.parametrize(
    "content",
    [b"", b"not a model", b"\x08\x08", b.linear().SerializeToString()[:-20]],
    ids=["empty", "text", "only a version", "cut off"],
)
def test_damaged_files_are_refused(inspect, content):
    assert refused(inspect, content) == "not_onnx"


def test_inconsistent_graph_is_refused(inspect):
    model = b.linear()
    model.graph.node[0].input[0] = "missing"
    assert refused(inspect, model) == "invalid_model"


def test_names_and_shapes_that_only_cause_trouble_are_refused(inspect):
    assert refused(inspect, b.linear([f"d{i}" for i in range(65)])) == "unsupported_type"
    # Names are stored, listed on every page, and printed in terminals and CI logs.
    assert refused(inspect, b.linear(("n" * 1_100_000, 4))) == "too_many_names"
    for name in ("\x1b]52;c;ZXZpbA==\x07", "a\n::error::injected", "\u202egnp.exe", "\u2028"):
        assert refused(inspect, b.linear((name, 4))) == "unprintable_name"
    # Unusual, and harmless: a wide space, a joiner that Persian needs, an emoji made of parts
    for name in (
        "入力\u3000画像",
        "\N{ARABIC LETTER YEH}\u200c\N{ARABIC LETTER KHAH}",
        "\N{WOMAN}\u200d\N{PERSONAL COMPUTER}",
    ):
        assert inspect(b.linear((name, 4)))["inputs"][0]["shape"] == [name, 4]
    model = b.linear()
    model.producer_name = "exporter\x1b[31m"
    assert "\x1b" not in inspect(model)["producer"]


def test_unsupported_inputs_are_refused(inspect):
    text = b.model(
        [helper.make_node("Identity", ["x"], ["y"])],
        [b.value("x", TensorProto.STRING, [1])],
        [b.value("y", TensorProto.STRING, [1])],
    )
    assert refused(inspect, text) == "unsupported_type"
    shapeless = b.linear()
    shapeless.graph.input[0].type.tensor_type.ClearField("shape")
    assert refused(inspect, shapeless) == "unknown_shape"


def test_custom_operators_are_refused(inspect):
    node = helper.make_node("Anything", ["x"], ["y"], domain="com.example")
    model = b.model(
        [node], [b.value("x", b.FLOAT, [1])], [b.value("y", b.FLOAT, [1])], domains=["com.example"]
    )
    assert refused(inspect, model) == "custom_operator"


def test_functions_defined_in_the_file_are_allowed(inspect):
    body = [helper.make_node("Add", ["a", "a"], ["b"])]
    function = helper.make_function(
        "local", "Double", ["a"], ["b"], body, [helper.make_opsetid("", 17)]
    )
    node = helper.make_node("Double", ["x"], ["y"], domain="local")
    model = b.model(
        [node],
        [b.value("x", b.FLOAT, [1])],
        [b.value("y", b.FLOAT, [1])],
        domains=["local"],
        functions=[function],
    )
    assert inspect(model)["operators"] == {"Double": 1}


def hide_in_initializer(model, tensor):
    model.graph.initializer.append(tensor)


def hide_in_subgraph(model, tensor):
    branch = helper.make_graph([helper.make_node("Identity", ["w"], ["z"])], "g", [], [], [tensor])
    model.graph.node.append(helper.make_node("If", ["c"], ["z"], then_branch=branch))


def hide_in_attribute_with_wrong_type(model, tensor):
    attribute = AttributeProto(name="value", type=AttributeProto.FLOAT, t=tensor)
    model.graph.node[0].attribute.append(attribute)


def hide_in_function_default(model, tensor):
    function = helper.make_function("local", "F", [], [], [], [helper.make_opsetid("", 17)])
    function.attribute_proto.append(AttributeProto(name="a", type=AttributeProto.TENSOR, t=tensor))
    model.functions.append(function)


def hide_in_sparse_attribute(model, tensor):
    attribute = AttributeProto(name="s", type=AttributeProto.SPARSE_TENSORS)
    attribute.sparse_tensors.add().values.CopyFrom(tensor)
    model.graph.node[0].attribute.append(attribute)


@pytest.mark.parametrize(
    "hide",
    [
        hide_in_initializer,
        hide_in_subgraph,
        hide_in_attribute_with_wrong_type,
        hide_in_function_default,
        hide_in_sparse_attribute,
    ],
)
def test_links_to_other_files_are_found_anywhere(inspect, hide):
    model = b.linear()
    hide(model, b.external_tensor())
    assert refused(inspect, model) == "external_data"


def test_compiled_vendor_binaries_are_refused_even_in_a_function_default(inspect):
    node = helper.make_node("EPContext", [], ["z"], domain="com.microsoft", ep_cache_context="x")
    graph = helper.make_graph([node], "g", [], [])
    function = helper.make_function("local", "F", [], [], [], [helper.make_opsetid("", 17)])
    function.attribute_proto.append(AttributeProto(name="a", type=AttributeProto.GRAPH, g=graph))
    model = b.linear()
    model.functions.append(function)
    assert refused(inspect, model) == "custom_operator"
