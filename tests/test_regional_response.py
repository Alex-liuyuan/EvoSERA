import torch
from sera_seg.regional_response import RegionalResponse, volume_features, response_loss


def example():
    torch.manual_seed(41)
    base = torch.randn(3, 6, 7, 9)
    own, x, centers = volume_features(base, base - 1, torch.randn(3, 6, 7, 9))
    return own, x, centers, torch.arange(3)


def test_cross_region_information_can_only_enter_joint_branch():
    o, x, c, ids = example()
    other = o.clone()
    other[:, 0, 1] += 2
    ref = RegionalResponse(3, joint=False)
    joint = RegionalResponse(3, joint=True)
    joint.load_state_dict(ref.state_dict())
    for net in (ref, joint):
        diff = (net(o, x, c, ids, 1) - net(other, x, c, ids, 1))[:, :, 1:]
        assert bool(diff.abs().max() > 0) == net.joint


def test_order_chunking_and_missing_foreground():
    own, x, c, ids = example()
    p = torch.tensor([2, 0, 1])
    net = RegionalResponse(3)
    y = net(own, x, c, ids, 1)
    torch.testing.assert_close(net(own[:, p], x, c[p], ids[p], 2), y[..., p])
    torch.testing.assert_close(net(own[:17], x[:17], c, ids, 1), y[:, :17])
    a, b, d = volume_features(torch.zeros(1, 6, 6, 6), torch.full((1, 6, 6, 6), -42.), torch.zeros(3, 6, 6, 6))
    assert torch.isfinite(net(a, b, d, ids[:1], 0)).all()


def test_unknown_annotation_has_no_supervision():
    own, x, c, ids = example()
    net = RegionalResponse(3)
    y = net(own, x, c, ids, 1)
    target = torch.zeros_like(y[0])
    weights = torch.ones(len(x))
    known = torch.tensor([True, False, True])
    loss = response_loss(y, target, weights, known)
    target[:, 1] = 1
    torch.testing.assert_close(loss, response_loss(y, target, weights, known))
    loss.backward()
    assert all(torch.isfinite(t.grad).all() for t in net.parameters())
