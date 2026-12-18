"""Version strings shared by the application and the standalone build script."""

VERSION = "1.6.0-beta"
NUMERIC_VERSION = VERSION.removesuffix("-beta")
FILE_VERSION = "V" + VERSION.replace(".", "").replace("-beta", "b")
