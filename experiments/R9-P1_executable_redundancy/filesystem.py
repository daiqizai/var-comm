"""In-memory filesystem and literal-only parser for the isolated DEV traces."""
import guard
import ast
import difflib
from functools import lru_cache
import posixpath

# Each spec declares required fields followed by any optional defaults.
SPEC = {
    'cd': ('folder',), 'ls': ('a',), 'pwd': (), 'mkdir': ('dir_name',),
    'touch': ('file_name',), 'cp': ('source','destination'), 'mv': ('source','destination'),
    'rm': ('file_name',), 'rmdir': ('dir_name',), 'cat': ('file_name',),
    'echo': ('content','file_name'), 'grep': ('file_name','pattern'),
    'find': ('path','name'), 'wc': ('file_name','mode'), 'sort': ('file_name',),
    'diff': ('file_name1','file_name2'), 'head': ('file_name','lines'),
    'tail': ('file_name','lines'), 'du': ('human_readable',)
}
DEFAULTS = {'a':False,'path':'.','name':'','mode':'l','lines':10,'human_readable':False}


def parse(raw):
    node = ast.parse(raw,mode='eval').body
    assert isinstance(node,ast.Call) and isinstance(node.func,ast.Name)
    op = node.func.id
    if op not in SPEC:
        return None
    fields = SPEC[op]
    assert len(node.args) <= len(fields)
    args = {k:ast.literal_eval(v) for k,v in zip(fields,node.args)}
    for kw in node.keywords:
        assert kw.arg in fields and kw.arg not in args
        args[kw.arg] = ast.literal_eval(kw.value)
    return (op,*(args[k] if k in args else DEFAULTS[k] for k in fields))


class Invalid(Exception):
    pass


def require(ok):
    if not ok:
        raise Invalid()


@lru_cache(maxsize=8192)
def resolve(cwd,name):
    return posixpath.normpath(posixpath.join(cwd,name))


class GorillaFileSystem:
    """Flat immutable strings as contents, None for directories. No OS calls."""
    def __init__(self, config):
        self.nodes = {'/':None}
        def load(parent, entries):
            for name,obj in entries.items():
                path = resolve(parent,name)
                if obj['type']=='directory':
                    self.nodes[path] = None
                    load(path,obj['contents'])
                else:
                    assert obj['type']=='file'
                    self.nodes[path] = obj['content']
        load('/',config['root'])
        self.cwd = '/'+next(iter(config['root']))
        require(self.nodes[self.cwd] is None)

    def clone(self):
        other = object.__new__(GorillaFileSystem)
        other.nodes = self.nodes.copy()
        other.cwd = self.cwd
        return other

    def state(self):
        return self.cwd,tuple(sorted(self.nodes.items()))

    def file(self,name):
        data = self.nodes.get(resolve(self.cwd,name))
        require(data is not None)
        return data

    def children(self):
        for path,data in self.nodes.items():
            if path!='/' and posixpath.dirname(path)==self.cwd:
                yield posixpath.basename(path),data

    def call(self,call):
        op,*args = call
        nodes = self.nodes
        def directory(path):
            return path in nodes and nodes[path] is None
        def target(name):
            p = resolve(self.cwd,name)
            require(directory(posixpath.dirname(p)) and not directory(p))
            return p
        if op=='pwd':
            return self.cwd
        if op=='ls':
            return tuple(sorted(k for k,_ in self.children() if args[0] or not k.startswith('.')))
        if op=='cd':
            path = resolve(self.cwd,args[0])
            require(directory(path))
            self.cwd = path
        elif op=='mkdir':
            path = target(args[0])
            require(path not in nodes)
            nodes[path] = None
        elif op=='touch':
            nodes.setdefault(target(args[0]),'')
        elif op=='echo':
            nodes[target(args[1])] = args[0]
        elif op in ('mv','cp'):
            src,dst = (resolve(self.cwd,name) for name in args)
            require(src in nodes and src!='/' and not (self.cwd+'/').startswith(src+'/'))
            if directory(dst):
                dst = resolve(dst,posixpath.basename(src))
            require(directory(posixpath.dirname(dst)) and not directory(dst))
            require(src!=dst and not dst.startswith(src+'/'))
            for k,v in list(nodes.items()):
                if k==src or k.startswith(src+'/'):
                    nodes[dst+k[len(src):]] = v
                    if op=='mv':
                        del nodes[k]
        elif op=='rm':
            self.file(args[0])
            del nodes[resolve(self.cwd,args[0])]
        elif op=='rmdir':
            path = resolve(self.cwd,args[0])
            require(directory(path) and path not in ('/',self.cwd)
                    and not any(k.startswith(path+'/') for k in nodes))
            del nodes[path]
        elif op=='find':
            path = resolve(self.cwd,args[0])
            require(directory(path))
            return tuple(sorted(k for k in nodes if k!=path and
                                k.startswith(path.rstrip('/')+'/') and args[1] in posixpath.basename(k)))
        elif op=='du':
            size = sum(len(v.encode()) for p,v in nodes.items()
                       if v and p.startswith(self.cwd.rstrip('/')+'/'))
            return f'{size} bytes' if args[0] else size
        elif op=='diff':
            a,b = (self.file(name).splitlines() for name in args)
            return tuple(difflib.unified_diff(a,b,lineterm=''))
        else:
            data = self.file(args[0])
            lines = data.splitlines()
            if op=='cat':
                return data
            if op=='grep':
                return tuple(v for v in lines if args[1] in v)
            if op=='sort':
                return tuple(sorted(lines))
            if op=='wc':
                return {'c':len(data),'w':len(data.split()),'l':len(lines)}[args[1]]
            if op in ('head','tail'):
                require(args[1]>=0)
                return tuple(lines[:args[1]] if op=='head' else lines[-args[1]:] if args[1] else [])
            raise ValueError(op)
        return None  # Successful mutation acknowledgement


def alternatives(fs,visible):
    """Public grammar conditioned only on the received slots and simulated prefix."""
    calls = set(visible)
    names = set()
    patterns = set()
    for op,*args in visible:
        for key,arg in zip(SPEC[op],args):
            if key in ('file_name','file_name1','file_name2','source','destination',
                       'folder','dir_name') and arg!='..':
                names.add(arg)
            if key=='pattern':
                patterns.add(arg)
    calls.update([('ls',False),('ls',True),('pwd',),('du',True),('find','.',''),('cd','..')])
    files,dirs = [],[]
    for name,value in fs.children():
        (dirs if value is None else files).append(name)
    for d in dirs:
        calls.update([('cd',d),('rmdir',d)])
    fresh = names-set(files)-set(dirs)
    for name in fresh:
        calls.update([('touch',name),('mkdir',name)])
    for f in files:
        calls.update([(op,f) for op in ('cat','sort','touch','rm')])
        calls.update([('wc',f,m) for m in 'lwc'])
        calls.update([('tail',f,n) for n in (1,5,10,20)])
        calls.update([('head',f,10),('find','.',f)])
        calls.update([('diff',f,g) for g in files if f!=g])
        calls.update([('grep',f,w) for w in patterns])
        for dst in set(dirs)|fresh:
            calls.update([('cp',f,dst),('mv',f,dst)])
    return sorted(calls)


def repairs(initial,received):
    """Yield unique successful completions. Erased calls are None, never inputs."""
    visible = tuple(c for c in received if c is not None)

    def visit(i,fs,seq,returns):
        while i<len(received) and received[i] is not None:
            call = received[i]
            try:
                value = fs.call(call)
            except Invalid:
                return
            seq += (call,)
            returns += (value,)
            i += 1
        if i==len(received):
            yield seq,fs.state(),returns
            return
        for call in alternatives(fs,visible):
            fork = fs.clone()
            try:
                value = fork.call(call)
            except Invalid:
                continue
            yield from visit(i+1,fork,seq+(call,),returns+(value,))

    yield from visit(0,initial.clone(),(),())
