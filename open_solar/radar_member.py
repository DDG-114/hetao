"""Fetch a named native radar scan using validated byte ranges from a published NCI ZIP."""
from __future__ import annotations

import io
import re
import struct
import time
import zipfile
import zlib

import requests


def get_range(session,url,start,end,size):
    for attempt in range(5):
        try:
            response=session.get(url,headers={"Range":f"bytes={start}-{end}","Accept-Encoding":"identity"},timeout=(15,75))
            if response.status_code!=206 or response.headers.get("Content-Range")!=f"bytes {start}-{end}/{size}":
                raise ValueError("Archive server did not return precisely the requested ZIP range")
            if len(response.content)!=end-start+1:
                raise ValueError("Incomplete native radar range")
            return response.content
        except (requests.RequestException,ValueError):
            if attempt==4: raise
            time.sleep(2**attempt)


class Directory(io.RawIOBase):
    def __init__(self,session,url):
        self.url,self.session=url,session
        header=session.head(url,headers={"Accept-Encoding":"identity"},timeout=(15,30))
        header.raise_for_status()
        self.size=int(header.headers["Content-Length"])
        self.last=max(0,self.size-65557)
        self.tail=get_range(session,url,self.last,self.size-1,self.size)
        self.at=0

    def seekable(self):
        return True

    def seek(self,offset,whence=0):
        self.at=offset if whence==0 else self.at+offset if whence==1 else self.size+offset
        return self.at

    def tell(self):
        return self.at

    def read(self,n=-1):
        if self.at<0: raise OSError("Negative ZIP directory offset")
        end=self.size if n<0 else min(self.size,self.at+n)
        if self.at>=end: return b""
        if self.at>=self.last:
            data=self.tail[self.at-self.last:end-self.last]
        else:
            data=get_range(self.session,self.url,self.at,end-1,self.size)
        self.at=end
        return data


def member(blob,info):
    if blob[:4]!=b"PK\x03\x04":
        raise ValueError("Native object lacks a ZIP local header")
    namesize,extra=struct.unpack_from("<HH",blob,26)
    actual=blob[30:30+namesize].decode("utf-8" if info.flag_bits&0x800 else "cp437")
    if actual!=info.filename:
        raise ValueError("Central directory and scan name differ")
    offset=30+namesize+extra
    packed=blob[offset:offset+info.compress_size]
    if info.compress_type==zipfile.ZIP_DEFLATED:
        raw=zlib.decompress(packed,-15)
    elif info.compress_type==zipfile.ZIP_STORED:
        raw=packed
    else: raise ValueError("Unsupported radar ZIP compression")
    if len(raw)!=info.file_size or zlib.crc32(raw)!=info.CRC:
        raise ValueError("Native scan disagrees with its original ZIP CRC or size")
    return raw


def entries(archive):
    infos=sorted(archive.infolist(),key=lambda info:info.header_offset)
    ends=[i.header_offset for i in infos[1:]]+[archive.start_dir]
    return [(i,end-1) for i,end in zip(infos,ends) if re.search(r"\d{8}_\d{6}\.pvol\.h5$",i.filename)]


def original(session,url,volume):
    directory=Directory(session,url)
    with zipfile.ZipFile(directory) as z:
        rows=[(info,end) for info,end in entries(z) if info.filename.rsplit("/",1)[-1]==volume]
        if len(rows)!=1: raise ValueError(f"Could not identify the listed native scan {volume}")
        info,end=rows[0]
        return member(get_range(session,url,info.header_offset,end,directory.size),info)
