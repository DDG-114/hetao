import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import zipfile
from unittest.mock import patch

import requests

import numpy as np

from open_solar.discussion import Discussions,clean
from open_solar.radar_model import RadarArchive
from open_solar.radar_download_cache import RangeSession, cached_response, install
from open_solar.run import file_hash


class NativeRangeTransfer(unittest.TestCase):
    def test_install_checks_both_transports_and_does_not_replace_completed_days(self):
        with TemporaryDirectory() as temp:
            root = Path(temp) / "original"
            stage = Path(temp) / "stage"
            (stage / "selected").mkdir(parents=True)
            (stage / "days").mkdir()
            archive = stage / "selected/40_20140608.pvol.zip"
            with zipfile.ZipFile(archive, "w") as out:
                out.writestr("scan.h5", b"original")
            day = stage / "days/20140608.npz"
            np.savez(day, stop=[5], member=["scan.h5"], echo=[[0.3]])
            source = {"date":"2014-06-08", "storage":"selected", "url":"https://example.invalid/"+archive.name,
                      "sha256":file_hash(archive), "extracted_sha256":file_hash(day), "source_member_sha256":{"scan.h5":"value"}}
            receipt = stage / "selected/20140608.json"
            receipt.write_text(json.dumps(source))
            install(root, stage)
            install(root, stage)
            self.assertEqual(file_hash(root / "days/20140608.npz"), file_hash(day))
            changed = dict(source, source_member_sha256={"scan.h5":"changed"})
            replacement = root / "replacement.json"
            replacement.write_text(json.dumps(changed))
            replacement.replace(root / "selected/20140608.json")
            with self.assertRaisesRegex(ValueError, "Official scan bytes differ"):
                install(root, stage)

    def test_keeps_earlier_native_bytes_and_requests_only_the_missing_suffix(self):
        url = "https://example.invalid/40_20140608.pvol.zip"
        with TemporaryDirectory() as temp:
            folder = Path(temp) / url.rsplit("/", 1)[-1]
            folder.mkdir()
            (folder / "source.json").write_text(json.dumps({"url":url, "size":12}))
            (folder / "2-7.part").write_bytes(b"cd")
            client = RangeSession(Path(temp))
            reply = cached_response(url, 206, {"Content-Range":"bytes 4-7/12"}, b"efgh")
            with patch.object(requests.Session, "get", return_value=reply) as download:
                found = client.get(url, headers={"Range":"bytes=2-7"})
                again = client.get(url, headers={"Range":"bytes=2-7"})
                download.assert_called_once()
                self.assertEqual(download.call_args.kwargs["headers"]["Range"], "bytes=4-7")
            self.assertEqual(found.content, b"cdefgh")
            self.assertEqual(again.content, b"cdefgh")
            self.assertEqual(found.headers["Content-Range"], "bytes 2-7/12")

    def test_wrong_range_or_overlong_body_preserves_the_partial_prefix(self):
        url = "https://example.invalid/archive.zip"
        with TemporaryDirectory() as temp:
            folder = Path(temp) / "archive.zip"
            folder.mkdir()
            (folder / "source.json").write_text(json.dumps({"url":url, "size":12}))
            part = folder / "2-7.part"
            part.write_bytes(b"cd")
            client = RangeSession(Path(temp))
            for header, body in (("bytes 0-3/12", b"abcd"), ("bytes 4-7/12", b"efghx")):
                reply = cached_response(url, 206, {"Content-Range":header}, body)
                with patch.object(requests.Session, "get", return_value=reply), self.assertRaises(ValueError):
                    client.get(url, headers={"Range":"bytes=2-7"})
                self.assertEqual(part.read_bytes(), b"cd")


class IssueBoundaries(unittest.TestCase):
    def test_radar_completion_buffer_and_stale_scan(self):
        a=RadarArchive.__new__(RadarArchive)
        a.stop=np.array([1800,3600,5400])
        a.echo=np.array([[.2],[.4],[.8]])
        when=np.array([3599,3600,5500,14000])
        values,stamp=a.gather(when,30,0)
        np.testing.assert_equal(stamp,[-1,1800,3600,-1])
        np.testing.assert_allclose(values[:,0],[np.nan,.2,.4,np.nan])
        _,old=a.gather(when,30,60)
        np.testing.assert_equal(old,[-1,-1,-1,5400])

    def test_discussion_filters_text_and_age(self):
        a=Discussions.__new__(Discussions)
        a.times=np.array([1000,5000])
        a.texts=np.array(["first","second"],dtype=object)
        result,stamps=a.at(np.array([2799,2800,6799,6800,100000]),30)
        np.testing.assert_equal(stamps,[-1,1000,1000,5000,-1])
        self.assertEqual(result[2],"first")
        doc="HEADER\n.SYNOPSIS...Coastal stratus.\n&&\n\n.MARINE...Very large waves.\n&&\n\n.AVIATION...Ceilings will lift."
        txt=clean(doc)
        self.assertIn("coastal stratus",txt)
        self.assertIn("ceilings will lift",txt)
        self.assertNotIn("waves",txt)


if __name__=="__main__":
    unittest.main()
