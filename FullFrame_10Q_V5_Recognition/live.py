"""Recognize V5-confirmed faces using a read-only local gallery."""
from pathlib import Path
from recognition import (DEFAULT_SIMILARITY, Pipeline, label, load_people,
                         match, options, stream)


def main():
    parser = options("V5 live face recognition")
    parser.add_argument("--similarity",type=float,default=DEFAULT_SIMILARITY)
    parser.add_argument("--video",type=Path)
    args = parser.parse_args()
    if not 0 <= args.similarity <= 1:
        parser.error("--similarity must be between 0 and 1")
    if args.video:
        args.video = args.video.resolve()
    people = load_people()
    print("Registered people:",len(people),"Cosine threshold:",args.similarity)

    def recognize(display,found):
        for rect,vector in found:
            if vector is None:
                label(display,rect,"Too small")
                continue
            name,score = match(vector,people,args.similarity)
            text = name if score is None else f"{name}  {score:.2f}"
            label(display,rect,text,(70,200,255) if name=="Unknown" else (112,245,145))
        if not people:
            label(display,(6,32),"Empty gallery | Run Register.cmd first")

    stream(args,"V5 Live Recognition",Pipeline(),recognize)


if __name__ == "__main__":
    main()
