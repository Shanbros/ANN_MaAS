"""Per-record sealed checkpoints for resumable, non-revealing held-out evaluation."""
from __future__ import annotations

import ctypes
import hashlib
import json
import os
from tempfile import NamedTemporaryFile
from ctypes import wintypes
from pathlib import Path


class UserScopeSealer:
    """Windows DPAPI current-user encryption; ciphertext is portable only in this user profile."""

    class _Blob(ctypes.Structure):
        _fields_=[('cbData',wintypes.DWORD),('pbData',ctypes.POINTER(ctypes.c_ubyte))]

    def _transform(self, payload: bytes, protect: bool) -> bytes:
        if os.name!='nt':
            raise RuntimeError('Held-out sealing requires Windows DPAPI user scope.')
        source_buffer=(ctypes.c_ubyte*len(payload)).from_buffer_copy(payload)
        source=self._Blob(len(payload),ctypes.cast(source_buffer,ctypes.POINTER(ctypes.c_ubyte)))
        target=self._Blob()
        if protect:
            ok=ctypes.windll.crypt32.CryptProtectData(
                ctypes.byref(source),None,None,None,None,0x1,ctypes.byref(target))
        else:
            ok=ctypes.windll.crypt32.CryptUnprotectData(
                ctypes.byref(source),None,None,None,None,0x1,ctypes.byref(target))
        if not ok:
            raise OSError('Windows DPAPI operation failed.')
        try:
            return ctypes.string_at(target.pbData,target.cbData)
        finally:
            ctypes.windll.kernel32.LocalFree(target.pbData)

    def seal(self, payload: bytes) -> bytes:
        return self._transform(payload,True)

    def unseal(self, payload: bytes) -> bytes:
        return self._transform(payload,False)


class SealedEvaluationStore:
    """Stores only encrypted per-question intents/results until a matrix-wide release."""

    def __init__(self, root: Path, sealer=None):
        self.root=Path(root)
        self.root.mkdir(parents=True,exist_ok=True)
        self.sealer=sealer or UserScopeSealer()

    @staticmethod
    def _key(sample_id: str) -> str:
        return hashlib.sha256(sample_id.encode('utf-8')).hexdigest()

    def _path(self, model: str, condition: str, sample_id: str, suffix: str):
        model_key=hashlib.sha256(model.encode()).hexdigest()[:16]
        condition_key=hashlib.sha256(condition.encode()).hexdigest()[:16]
        return self.root/model_key/condition_key/(self._key(sample_id)+suffix)

    def _write(self,path,payload):
        path.parent.mkdir(parents=True,exist_ok=True)
        ciphertext=self.sealer.seal(json.dumps(payload,ensure_ascii=False,sort_keys=True).encode('utf-8'))
        temp=path.with_suffix(path.suffix+'.tmp')
        temp.write_bytes(ciphertext)
        os.replace(temp,path)

    def _read(self,path):
        raw=self.sealer.unseal(path.read_bytes())
        return json.loads(raw.decode('utf-8'))

    def mark_started(self,model,condition,sample_id,metadata):
        path=self._path(model,condition,sample_id,'.intent.dpapi')
        if path.exists():
            return False
        self._write(path,{'sample_id':sample_id,'status':'request_started',**metadata})
        return True

    def intent_exists(self,model,condition,sample_id):
        return self._path(model,condition,sample_id,'.intent.dpapi').exists()

    def load_result(self,model,condition,sample_id):
        path=self._path(model,condition,sample_id,'.result.dpapi')
        return self._read(path) if path.exists() else None

    def save_result(self,model,condition,sample_id,result):
        path=self._path(model,condition,sample_id,'.result.dpapi')
        path.parent.mkdir(parents=True,exist_ok=True)
        if path.exists():
            raise FileExistsError(path)
        payload=json.dumps({**result,'sample_id':sample_id},ensure_ascii=False,sort_keys=True)
        ciphertext=self.sealer.seal(payload.encode('utf-8'))
        with NamedTemporaryFile(dir=path.parent,suffix='.tmp',delete=False) as stream:
            temp=Path(stream.name)
        try:
            with temp.open('wb') as stream:
                stream.write(ciphertext)
                stream.flush(); os.fsync(stream.fileno())
            # Publish the complete ciphertext without replacing an existing result.
            os.link(temp,path)
        finally:
            temp.unlink()

    def unresolved_intents(self):
        result=[]
        for path in self.root.rglob('*.intent.dpapi'):
            counterpart=path.with_name(path.name.replace('.intent.dpapi','.result.dpapi'))
            if not counterpart.exists():
                result.append(self._read(path))
        return result

    def authorize_single_pending_resend(self, reserved_cost_cny=1.0):
        """User-authorized exception: archive exactly one pending intent, once only."""
        if reserved_cost_cny <= 0:
            raise ValueError('Unknown original request requires a positive cost reservation.')
        pending=[p for p in self.root.rglob('*.intent.dpapi') if not
                 p.with_name(p.name.replace('.intent.dpapi','.result.dpapi')).exists()]
        if len(pending)!=1:
            raise RuntimeError('Exactly one unresolved intent is required for this exception.')
        path=pending[0]
        archive=path.with_name(path.name.replace('.intent.dpapi','.original_before_resend.dpapi'))
        if archive.exists():
            raise RuntimeError('The single resend exception was already used; refusing another resend.')
        intent=self._read(path)
        self._write(archive,{**intent,'reserved_cost_cny':reserved_cost_cny,
                            'protocol_exception':'user_authorized_one_resend'})
        path.unlink()
        return {'authorized_resends':1,'original_preserved':True}

    def load_intent(self,model,condition,sample_id):
        path=self._path(model,condition,sample_id,'.intent.dpapi')
        return self._read(path) if path.exists() else None

    def clear_intent_without_request(self,model,condition,sample_id):
        """Remove only a sealed intent proven not to have emitted a provider request."""
        intent=self.load_intent(model,condition,sample_id)
        if intent is None or intent.get('status')!='request_started':
            raise RuntimeError('Intent is not eligible for safe pre-request clearing.')
        self._path(model,condition,sample_id,'.intent.dpapi').unlink()

    def load_results(self,model,condition):
        model_key=hashlib.sha256(model.encode()).hexdigest()[:16]
        condition_key=hashlib.sha256(condition.encode()).hexdigest()[:16]
        directory=self.root/model_key/condition_key
        if not directory.exists():
            return {}
        output={}
        for path in directory.glob('*.result.dpapi'):
            item=self._read(path)
            output[item['sample_id']]=item
        return output

    def mark_matrix_started(self,manifest_hash,models,conditions,sample_hash,selection_hash=None):
        path=self.root/'matrix_started.dpapi'
        if path.exists():
            marker=self._read(path)
            if (marker.get('manifest_hash'),marker.get('models'),marker.get('conditions'),
                    marker.get('sample_hash'),marker.get('selection_hash'))!=(manifest_hash,list(models),list(conditions),sample_hash,selection_hash):
                raise RuntimeError('Sealed evaluation identity mismatch; refusing resume.')
            marker['resume_count']=marker.get('resume_count',0)+1
            self._write(path,marker)
            return marker
        marker={'status':'started','manifest_hash':manifest_hash,'models':list(models),
                'conditions':list(conditions),'sample_hash':sample_hash,'selection_hash':selection_hash,'resume_count':0}
        self._write(path,marker)
        return marker

    def release_matrix(self,manifest_hash,models,conditions,sample_ids,selection_hash=None):
        matrix_marker=self._read(self.root/'matrix_started.dpapi')
        if (matrix_marker.get('manifest_hash')!=manifest_hash or matrix_marker.get('models')!=list(models) or
                matrix_marker.get('conditions')!=list(conditions) or
                matrix_marker.get('sample_hash')!=hashlib.sha256(''.join(sample_ids).encode()).hexdigest() or
                matrix_marker.get('selection_hash')!=selection_hash):
            raise RuntimeError('Release identity does not match the sealed matrix identity.')
        expected=set(sample_ids)
        results={}
        for model in models:
            for condition in conditions:
                rows=self.load_results(model,condition)
                if set(rows)!=expected:
                    raise RuntimeError('Cannot release partial held-out results before every condition is complete.')
                results[f'{model}/{condition}']=[rows[sample_id] for sample_id in sample_ids]
        marker={'status':'released','manifest_hash':manifest_hash,
                'models':list(models),'conditions':list(conditions),
                'sample_count':len(sample_ids)}
        self._write(self.root/'matrix_released.dpapi',marker)
        return results

    def aggregate_usage_cny(self):
        total=0.0
        for path in self.root.rglob('*.original_before_resend.dpapi'):
            total+=float(self._read(path)['reserved_cost_cny'])
        for path in self.root.rglob('*.result.dpapi'):
            total+=float(self._read(path).get('estimated_cost_cny',0.0))
        for path in self.root.rglob('*.intent.dpapi'):
            result_path=path.with_name(path.name.replace('.intent.dpapi','.result.dpapi'))
            if not result_path.exists():
                intent=self._read(path)
                if 'reserved_cost_cny' not in intent:
                    raise RuntimeError('Unresolved in-flight request has no durable budget reservation.')
                total+=float(intent['reserved_cost_cny'])
        return total
