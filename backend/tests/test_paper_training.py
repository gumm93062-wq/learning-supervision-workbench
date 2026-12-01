import json, zipfile
from types import SimpleNamespace
import pytest
from fastapi import HTTPException
from app import paper_training as paper

def store(tmp_path):
    request=SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(storage=SimpleNamespace(data_dir=tmp_path/'data'),settings=SimpleNamespace(project_root=tmp_path))))
    return paper.PaperStore(request)

def test_pairing_and_registration(tmp_path,monkeypatch):
    source=tmp_path/'source';source.mkdir();monkeypatch.setattr(paper,'SOURCE',source)
    with zipfile.ZipFile(source/'300W-LP.zip','w') as z:
        for n in ['face.jpg','face.mat','unpaired.jpg']: z.writestr(n,b'test')
    s=store(tmp_path); result=s.scan()
    assert result[0]['samples']==1
    assert s.read(s.root/'datasets.json')==result

def test_reject_traversal(tmp_path):
    with pytest.raises(HTTPException): store(tmp_path).runpath('../outside')

def test_duplicate_guard(tmp_path):
    paper._active.add('test')
    try:
        with pytest.raises(HTTPException) as exc: store(tmp_path).launch(paper.RunConfig())
        assert exc.value.status_code==409
    finally: paper._active.discard('test')

def test_api_empty_and_missing_checkpoint(client):
    r=client.get('/api/paper-training'); assert r.status_code==200
    assert r.json()['datasets']==[]
    assert client.get('/api/paper-training/runs/not-valid/checkpoint').status_code==400
