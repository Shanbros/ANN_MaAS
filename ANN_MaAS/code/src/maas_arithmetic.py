"""Non-executing interpreter for a deliberately restricted Programmer subset.

No exec/eval/imports/calls/attributes/loops/files/network. This is not an OS sandbox
and does not claim compatibility with arbitrary Python from the paper implementation.
"""
import ast
import operator
import math


def run_arithmetic_program(source):
    if not isinstance(source,str) or len(source)>8000: raise ValueError('Program too large.')
    tree=ast.parse(source)
    if len(list(ast.walk(tree)))>500 or len(tree.body)!=1: raise ValueError('Program complexity rejected.')
    function=tree.body[0]
    if (not isinstance(function,ast.FunctionDef) or function.name!='solve' or function.decorator_list or
            function.args.args or function.args.posonlyargs or function.args.kwonlyargs or
            function.args.vararg or function.args.kwarg or function.args.defaults or
            function.args.kw_defaults or function.returns):
        raise ValueError('Expected a plain solve() function.')
    env={}; operations=0
    binary={ast.Add:operator.add,ast.Sub:operator.sub,ast.Mult:operator.mul,
            ast.Div:operator.truediv,ast.FloorDiv:operator.floordiv,ast.Mod:operator.mod,ast.Pow:operator.pow}
    def expression(node):
        nonlocal operations
        operations+=1
        if operations>300: raise ValueError('Operation limit exceeded.')
        if isinstance(node,ast.Constant) and type(node.value) in (int,float): value=node.value
        elif isinstance(node,ast.Name) and node.id in env: value=env[node.id]
        elif isinstance(node,ast.UnaryOp) and isinstance(node.op,(ast.UAdd,ast.USub)):
            value=expression(node.operand)*(1 if isinstance(node.op,ast.UAdd) else -1)
        elif isinstance(node,ast.BinOp) and type(node.op) in binary:
            left,right=expression(node.left),expression(node.right)
            if isinstance(node.op,ast.Pow) and abs(right)>12: raise ValueError('Exponent limit exceeded.')
            value=binary[type(node.op)](left,right)
        else: raise ValueError('Unsupported arithmetic syntax.')
        if type(value) not in (int,float) or abs(value)>10**100 or (type(value) is float and not math.isfinite(value)):
            raise ValueError('Invalid or excessive arithmetic result.')
        return value
    for statement in function.body:
        if isinstance(statement,ast.Assign) and len(statement.targets)==1 and isinstance(statement.targets[0],ast.Name):
            name=statement.targets[0].id
            if name.startswith('_'): raise ValueError('Private names rejected.')
            env[name]=expression(statement.value)
        elif isinstance(statement,ast.Return): return str(expression(statement.value))
        else: raise ValueError('Only arithmetic assignments and return are supported.')
    raise ValueError('Program must return a number.')
