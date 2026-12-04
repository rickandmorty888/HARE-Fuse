"""Load pinned original components without executing their experiment entrypoints."""
import ast
import importlib.util
import sys
from pathlib import Path

from contracts import ContractError


def module(name,path):
    spec=importlib.util.spec_from_file_location(name,Path(path))
    m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m)
    return m


def definitions(path,names,namespace):
    tree=ast.parse(Path(path).read_text(encoding="utf-8-sig"))
    nodes=[n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name in names]
    if {n.name for n in nodes}!=set(names):raise ContractError("pinned source definitions changed")
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),"exec"),namespace)
    return namespace
