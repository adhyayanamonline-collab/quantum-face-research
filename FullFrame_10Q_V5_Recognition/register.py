"""Register one consenting person from the laptop camera."""
from time import monotonic
from recognition import (Pipeline, SAMPLES, label, load_people, np,
                         options, save_person, stream, unit)


class Registration:
    def __init__(self, name, pipeline):
        self.name = name
        self.pipeline = pipeline
        self.samples = []
        self.active = False
        self.next_sample = 0
        self.saved = False

    def start(self):
        self.active = True
        self.samples.clear()
        self.next_sample = 0

    def __call__(self, display, found):
        message = "SPACE to start | Q to cancel"
        if self.active:
            message = "Show one fully visible face"
            if self.pipeline.net.accepted == 1 and len(found) == 1:
                rect, vector = found[0]
                message = "Move closer"
                if vector is not None and min(rect[2]-rect[0]+1,rect[3]-rect[1]+1)>=72:
                    message = "Look forward and turn slightly"
                    now = monotonic()
                    if now >= self.next_sample:
                        if self.samples and vector @ unit(np.mean(self.samples,axis=0)) < .45:
                            message = "Face changed | SPACE to restart"
                        else:
                            self.samples.append(vector)
                            self.next_sample = now + .30
            if len(self.samples) == SAMPLES:
                save_person(self.name,self.samples)
                self.saved = True
                print("Registered",self.name)
                return True
            message = f"{len(self.samples)}/{SAMPLES}   {message}"
        label(display,(6,32),message)
        return False


def main():
    parser = options("Register one face locally")
    parser.add_argument("name",nargs="?",help="Display name, e.g. Alex")
    args = parser.parse_args()
    name = (args.name or input("Name: ")).strip()
    if not name.isascii() or not name.isprintable() or not 1<=len(name)<=30 or name.lower()=="unknown":
        parser.error("Use 1-30 printable ASCII characters. Unknown is reserved.")
    if name.casefold() in {n.casefold() for n in load_people()}:
        parser.error("Name already registered. Choose a different name.")
    pipeline = Pipeline()
    registration = Registration(name,pipeline)
    stream(args,"V5 Register - "+name,pipeline,registration)
    if not registration.saved:
        print("Registration cancelled. Nothing saved.")


if __name__ == "__main__":
    main()
