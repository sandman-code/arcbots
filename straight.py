import keyboard
import time
import socket


def main():
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.connect(("192.168.1.172", 3000))
        while True:

            if keyboard.is_pressed("w"):
                s.sendall(b"w")
            elif keyboard.is_pressed("a"):
                s.sendall(b"a")
            elif keyboard.is_pressed("d"):
                s.sendall(b"d")
            elif keyboard.is_pressed("s"):
                s.sendall(b"s")
            elif keyboard.is_pressed("z"):
                s.sendall(b"z")
            elif keyboard.is_pressed("x"):
                s.sendall(b"x")
            else:
                s.sendall(b"v")
            time.sleep(0.1)

    except Exception as e:
        print(e)
        print("Stopping server...")
        s.close()


if __name__ == "__main__":
    main()
