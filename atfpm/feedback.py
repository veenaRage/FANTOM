"""Feedback on ATFPM. It is saved as an issue on GitHub, which everybody can read.

    python -m atfpm feedback
    python -m atfpm feedback --rating 4 --text "The report is clear, but ..."

This opens the form in the browser with your text filled in. Nothing is sent until you press the button there, for which
you need a GitHub account.
"""

import argparse
import platform
import sys
import urllib.parse
import webbrowser
from importlib import metadata

FORM = "https://github.com/veenaRage/atfpm/issues/new"
RATINGS = {5: "5 - very good", 4: "4 - good", 3: "3 - fair", 2: "2 - poor", 1: "1 - very poor"}


def version() -> str:
    """The version of ATFPM."""
    try:
        return metadata.version("atfpm")
    except metadata.PackageNotFoundError:
        return "unknown"


def feedbackLink(text: str = "", rating: int | None = None) -> str:
    """The address of the form, filled in. It holds the versions of ATFPM, Python and the operating system."""
    if rating is not None and rating not in RATINGS:
        raise ValueError(f"rating={rating!r} must be a whole number from 1 to 5")
    fields = {"template": "feedback.yml", "feedback": text[:4000],
              "versions": f"atfpm {version()}, Python {platform.python_version()}, {platform.system()}"}
    if rating is not None:
        fields["rating"] = RATINGS[rating]
    return FORM + "?" + urllib.parse.urlencode({name: value for name, value in fields.items() if value})


def feedback(text: str = "", rating: int | None = None) -> str:
    """Open the form in the browser, and return its address."""
    link = feedbackLink(text, rating)
    webbrowser.open(link)
    return link


def main(arguments=None) -> int:
    """Run the command line and return its exit status."""
    parser = argparse.ArgumentParser(prog="python -m atfpm feedback", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--text", default="")
    parser.add_argument("--rating", type=int, choices=sorted(RATINGS))
    parser.add_argument("--no-browser", action="store_true", help="only print the address")
    options = parser.parse_args(arguments)
    link = (feedbackLink if options.no_browser else feedback)(options.text, options.rating)
    print(f"The form is public. Check it and press the button there to send it:\n{link}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
