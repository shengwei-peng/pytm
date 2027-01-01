"""Regression tests for nested trust-boundary predicates."""

import pytest

from pytm import TM, Actor, Boundary, Dataflow, Server


@pytest.fixture(autouse=True)
def reset_tm():
    TM.reset()
    yield
    TM.reset()


def test_nested_boundary_inside_crosses_enters_exits():
    """Predicates should see ancestor boundaries for nested elements (issue #429)."""
    TM("test")
    parent = Boundary("parent")
    child = Boundary("child", inBoundary=parent)
    server = Server("server", inBoundary=child)
    user = Actor("user")
    inbound = Dataflow(user, server, "request")
    outbound = Dataflow(server, user, "response")

    assert server.inside(child)
    assert server.inside(parent)
    assert child.inside(parent)
    assert not child.inside(child)
    assert not parent.inside(child)

    assert inbound.crosses(child)
    assert inbound.crosses(parent)
    assert inbound.enters(child)
    assert inbound.enters(parent)
    assert not inbound.exits(parent)

    assert outbound.crosses(child)
    assert outbound.crosses(parent)
    assert outbound.exits(child)
    assert outbound.exits(parent)
    assert not outbound.enters(parent)


def test_deeply_nested_boundaries():
    TM("deep")
    grandparent = Boundary("grandparent")
    parent = Boundary("parent", inBoundary=grandparent)
    child = Boundary("child", inBoundary=parent)
    server = Server("server", inBoundary=child)
    user = Actor("user")
    flow = Dataflow(user, server, "request")

    assert server.inside(child)
    assert server.inside(parent)
    assert server.inside(grandparent)
    assert child.inside(grandparent)
    assert flow.crosses(grandparent)
    assert flow.enters(grandparent)


def test_internal_flows_do_not_cross_shared_ancestor():
    TM("internal")
    parent = Boundary("parent")
    child_a = Boundary("child_a", inBoundary=parent)
    child_b = Boundary("child_b", inBoundary=parent)
    outer_server = Server("outer_server", inBoundary=parent)
    server_a = Server("server_a", inBoundary=child_a)
    server_b = Server("server_b", inBoundary=child_b)

    parent_to_child = Dataflow(outer_server, server_a, "parent to child")
    assert not parent_to_child.crosses(parent)
    assert parent_to_child.crosses(child_a)

    sibling_flow = Dataflow(server_a, server_b, "sibling flow")
    assert not sibling_flow.crosses(parent)
    assert sibling_flow.crosses(child_a)
    assert sibling_flow.crosses(child_b)


def test_flow_between_unrelated_and_nested_boundaries():
    TM("unrelated")
    internet = Boundary("internet")
    parent = Boundary("parent")
    child = Boundary("child", inBoundary=parent)
    user = Actor("user", inBoundary=internet)
    server = Server("server", inBoundary=child)
    flow = Dataflow(user, server, "request")

    assert not server.inside(internet)
    assert server.inside(internet, parent)
    assert not server.inside()
    assert flow.crosses(parent)
    assert flow.crosses(child)
    assert flow.crosses(internet)


def test_inside_matches_ancestor_boundary_subclass():
    class CustomBoundary(Boundary):
        pass

    class OtherBoundary(Boundary):
        pass

    TM("subclass")
    parent = CustomBoundary("custom_parent")
    child = Boundary("child", inBoundary=parent)
    server = Server("server", inBoundary=child)
    outside = Actor("outside")

    assert server.inside(CustomBoundary)
    assert server.inside(Boundary)
    assert not server.inside(OtherBoundary)
    assert not outside.inside(CustomBoundary)
    assert not outside.inside(Boundary)
    assert not outside.inside(parent)


def test_inside_rejects_cyclic_boundary_hierarchy():
    TM("cycle")
    outer = Boundary("outer")
    inner = Boundary("inner", inBoundary=outer)
    server = Server("server", inBoundary=inner)
    outer.inBoundary = inner

    with pytest.raises(ValueError, match="Cyclic trust boundary hierarchy"):
        server.inside(outer)

def reset_tm():
    TM.reset()
    yield
    TM.reset()
  """Regression tests for nested trust-boundary predicates."""
