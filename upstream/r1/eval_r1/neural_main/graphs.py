"""Capture only pure tensor operations. Entropy coder, tags and RX stay independent."""
import torch
from neural_r1.s2_plh_codec import S2PLHCodec,RefFrame,checkpoint,pad,resize
import torch.nn.functional as F


class Graphs:
    def __init__(self):
        self.store = {}
        self.stream = torch.cuda.Stream()

    def call(self,key,fn,*args):
        key = key,tuple((x.shape,x.stride()) for x in args)
        if key not in self.store:
            inputs = [x.clone() for x in args]
            self.stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(self.stream):
                for _ in range(3):
                    out = fn(*inputs)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph,stream=self.stream):
                    out = fn(*inputs)
            torch.cuda.current_stream().wait_stream(self.stream)
            self.store[key] = graph,inputs,out
        graph,inputs,out = self.store[key]
        for buf,x in zip(inputs,args):
            buf.copy_(x)
        graph.replay()
        return tuple(x.clone() for x in out)


class FastCodec(S2PLHCodec):
    graphs = None

    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        if self.graphs is None:
            FastCodec.graphs = Graphs()
            FastCodec.nets = (self.i,self.p)
        assert self.fixed and self.nets==(self.i,self.p)

    def context(self,ref,size):
        p = self.p
        def run(x):
            if from_frame:
                f = p.feature_adaptor_i(F.pixel_unshuffle(x,8))
            else:
                f = p.feature_adaptor_p(x)
            return p.feature_extractor(f,torch.ones_like(p.q_feature[:1]))
        from_frame = ref.feature is None or ref.frame.shape[-2:]!=size
        return self.graphs.call(('context',from_frame),run,
                pad(resize(ref.frame,size)) if from_frame else ref.feature)

    def enc_p(self,*args):
        return self.graphs.call('P',super().enc_p,*args)

    def enc_i(self,*args):
        return self.graphs.call('I',super().enc_i,*args)

    def recon(self,h,y,ctx):
        q = h.qp
        if h.idr:
            def image(y,scale):
                return (checkpoint(self.i.dec(y,scale).clamp(0,1)),)
            x, = self.graphs.call('decI',image,y,self.i.q_scale_dec[q:q+1])
            return RefFrame(None,x,0)
        def video(*args):
            x,f = self.p.get_recon_and_feature(*args)
            return checkpoint(x),checkpoint(f)
        x,f = self.graphs.call('decP',video,y,ctx,self.p.q_decoder[q:q+1],self.p.q_recon[q:q+1])
        assert x.shape[-2:]==self.shape(h.scale_idx)
        return RefFrame(f,x,1-h.parent_seq)
