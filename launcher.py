import sys


def run() -> None:
    if len(sys.argv) > 1 and sys.argv[1] == "--menubar":
        del sys.argv[1]
        import menubar

        menubar.main()
        return
    import plumbline

    plumbline.main()


if __name__ == "__main__":
    run()
