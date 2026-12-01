import io,zipfile
import numpy as np
import pytest
from PIL import Image
from scipy.io import savemat
from fastapi import HTTPException
from app import paper_catalog as catalog

def archive(tmp_path):
    image=io.BytesIO();Image.new('RGB',(80,60),'white').save(image,format='JPEG')
    mat=io.BytesIO();savemat(mat,{'Pose_Para':np.array([[.1,.2,-.3,0,0,0,1]]),'pt2d':np.array([[10,60],[15,45]])})
    with zipfile.ZipFile(tmp_path/'300W-LP.zip','w') as z:
        z.writestr('one.jpg',image.getvalue());z.writestr('one.mat',mat.getvalue());z.writestr('orphan.jpg',image.getvalue())
    return tmp_path

def test_labels_pagination_and_thumbnail(tmp_path):
    root=archive(tmp_path);result=catalog.samples(root,'300W-LP.zip',0,8)
    assert result['total']==1
    assert result['items'][0]['label']['yaw']==pytest.approx(11.4591559)
    assert catalog.samples(root,'300W-LP.zip',1,8)['items']==[]
    im=Image.open(io.BytesIO(catalog.thumbnail(root,'300W-LP.zip',0)))
    assert im.size==(80,60)
    with pytest.raises(HTTPException):catalog.thumbnail(root,'300W-LP.zip',-1)

def test_path_boundary(tmp_path):
    with pytest.raises(HTTPException):catalog.archive_path(tmp_path,'../private.zip')

def test_api_bounds(client):
    assert client.get('/api/paper-training/samples/300W-LP.zip?offset=-1').status_code==422
    assert client.get('/api/paper-training/samples/300W-LP.zip?limit=10000').status_code==422
