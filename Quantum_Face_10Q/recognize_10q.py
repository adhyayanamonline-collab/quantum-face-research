"""Start the liveness-gated webcam recognizer. Enrollment is always explicit."""
import argparse
import json
from pathlib import Path
from identity_gallery import Gallery, LiveIdentity, valid_name

ROOT = Path(__file__).resolve().parent


def session(enroll=None, folder=None):
    from identity_encoder import IdentityEncoder
    enc = IdentityEncoder()
    report = json.loads((ROOT/'identity_benchmark.json').read_text())
    if enc.version != report['version']:
        raise ValueError('Model projection differs from calibration. Check the model and environment.')
    threshold = report['three_circuit']['calibration']['threshold']
    gallery = Gallery(enc.version, threshold, folder, report['margin'])
    if enroll and any(enroll.casefold()==name.casefold() for name in gallery.entries):
        raise ValueError('This name is already enrolled. No template changed.')
    return LiveIdentity(enc, gallery, enroll)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--enroll', action='store_true', help='Register one consenting person after a live check')
    args = parser.parse_args()
    name = None
    if args.enroll:
        print('Register only yourself or a person who has agreed.')
        print('After liveness, three views are combined into one template stored under your Windows account.')
        print('No webcam photos are saved. Leave the name blank to cancel.')
        name = input('Display name: ').strip()
        if not name:
            return
        valid_name(name)
    print('Loading SFace, the 6/6/4-qubit ensemble and 512-D fusion...')
    identity = session(name)
    print('Enrolled identities:', len(identity.gallery.entries))
    print('Complete both head turns, then look forward. Q closes the camera.')
    from live_street_10q import main as preview
    preview(identity)

if __name__ == '__main__':
    main()
