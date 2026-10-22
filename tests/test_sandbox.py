"""路径沙箱测试。

这是安全相关的一环：用户用自然语言给路径，Agent 解析后可能是任意字符串。
如果只在字符串层面做前缀匹配，`/allowed/../../etc` 就能绕过去。
这里验证 resolve 之后再做包含判断是有效的。
"""

from __future__ import annotations

from pathlib import Path

import pytest

from annotate_ag.services import storage


@pytest.fixture
def sandbox(tmp_path):
    """造一个 allowed/ 与 outside/ 并列的目录结构。"""
    allowed = tmp_path / "allowed"
    outside = tmp_path / "outside"
    (allowed / "imgs").mkdir(parents=True)
    (allowed / "imgs" / "a.jpg").write_bytes(b"x")
    outside.mkdir()
    (outside / "secret.jpg").write_bytes(b"y")
    return allowed, outside


def test_allows_path_under_root(sandbox):
    allowed, _ = sandbox
    got = storage.resolve_under_roots(allowed / "imgs", roots=[allowed])
    assert got == (allowed / "imgs").resolve()


def test_allows_root_itself(sandbox):
    allowed, _ = sandbox
    assert storage.resolve_under_roots(allowed, roots=[allowed]) == allowed.resolve()


def test_rejects_outside_path(sandbox):
    allowed, outside = sandbox
    with pytest.raises(storage.PathNotAllowed):
        storage.resolve_under_roots(outside / "secret.jpg", roots=[allowed])


def test_rejects_dotdot_escape(sandbox):
    """字符串前缀匹配会放过这个，resolve 之后必须被拒绝。"""
    allowed, _ = sandbox
    evil = allowed / "imgs" / ".." / ".." / "outside" / "secret.jpg"
    with pytest.raises(storage.PathNotAllowed):
        storage.resolve_under_roots(evil, roots=[allowed])


def test_rejects_symlink_escape(sandbox):
    allowed, outside = sandbox
    link = allowed / "imgs" / "link_to_outside"
    try:
        link.symlink_to(outside)
    except OSError:
        pytest.skip("该文件系统不支持符号链接")
    with pytest.raises(storage.PathNotAllowed):
        storage.resolve_under_roots(link / "secret.jpg", roots=[allowed])


def test_sibling_prefix_not_confused(tmp_path):
    """`/a/allowed_evil` 不应被误判为在 `/a/allowed` 之下。"""
    root = tmp_path / "allowed"
    evil = tmp_path / "allowed_evil"
    root.mkdir()
    evil.mkdir()
    (evil / "f.jpg").write_bytes(b"z")
    with pytest.raises(storage.PathNotAllowed):
        storage.resolve_under_roots(evil / "f.jpg", roots=[root])


def test_resolve_dir_requires_existing_directory(sandbox):
    allowed, _ = sandbox
    with pytest.raises(storage.PathNotFound):
        storage.resolve_dir(allowed / "nope", roots=[allowed])
    with pytest.raises(storage.PathNotFound):
        storage.resolve_dir(allowed / "imgs" / "a.jpg", roots=[allowed])


def test_safe_export_name_strips_traversal():
    assert "/" not in storage.safe_export_name("../../etc/passwd")
    assert ".." not in storage.safe_export_name("../../etc/passwd")
    assert storage.safe_export_name("") == "export"
    assert storage.safe_export_name("我的数据集_v1") != ""


def test_index_folder_rejects_outside(sandbox):
    allowed, outside = sandbox
    with pytest.raises(storage.PathNotAllowed):
        storage.index_folder(outside, cfg=_FakeCfg(allowed))


def test_index_folder_finds_images(sandbox):
    allowed, _ = sandbox
    refs = storage.index_folder(allowed, cfg=_FakeCfg(allowed))
    assert len(refs) == 1
    assert refs[0].rel_path == "imgs/a.jpg"
    assert refs[0].file_key  # 特征缓存键不应为空


class _FakeCfg:
    """最小配置替身，避免测试依赖真实 configs/default.yaml 里的路径。"""

    def __init__(self, root: Path):
        self._root = root
        self.allowed_roots = [root]

    def get(self, dotted, default=None):
        return {
            "indexing.image_extensions": [".jpg", ".jpeg", ".png"],
            "indexing.ignore_dirs": [".git"],
        }.get(dotted, default)
