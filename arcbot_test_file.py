import RPi.GPIO as GPIO
import time
import keyboard
import socket
import kinematics as kin

# Define GPIO pin for PWM
PWM_PIN = 16  # Change based on your setup


# Setup
GPIO.setmode(GPIO.BCM)  # Use Broadcom pin numbering

# Forward
GPIO.setup(17, GPIO.OUT)
GPIO.setup(16, GPIO.OUT)
GPIO.setup(23, GPIO.OUT)


# Backward
GPIO.setup(27, GPIO.OUT)
GPIO.setup(25, GPIO.OUT)
GPIO.setup(24, GPIO.OUT)

# Initialize PWM
FREQ = 1000  # PWM frequency in Hz
pwm_1 = GPIO.PWM(17, FREQ)
pwm_1.start(0)  # Start with 0% duty cycle

pwm_2 = GPIO.PWM(16, FREQ)
pwm_2.start(0)

pwm_3 = GPIO.PWM(23, FREQ)
pwm_3.start(0)

pwm_4 = GPIO.PWM(27, FREQ)
pwm_4.start(0)

pwm_5 = GPIO.PWM(25, FREQ)
pwm_5.start(0)

pwm_6 = GPIO.PWM(24, FREQ)
pwm_6.start(0)


def set_motor_1(speed):
    if speed > 0:

        pwm_1.ChangeDutyCycle(0)
        pwm_4.ChangeDutyCycle(kin.convert_to_pwm(abs(speed)))

    else:
        pwm_4.ChangeDutyCycle(0)
        pwm_1.ChangeDutyCycle(kin.convert_to_pwm(abs(speed)))


def set_motor_2(speed):
    if speed > 0:
        pwm_5.ChangeDutyCycle(0)
        pwm_2.ChangeDutyCycle(kin.convert_to_pwm(abs(speed)))
    else:
        pwm_2.ChangeDutyCycle(0)
        pwm_5.ChangeDutyCycle(kin.convert_to_pwm(abs(speed)))


def set_motor_3(speed):
    if speed > 0:
        pwm_6.ChangeDutyCycle(0)
        pwm_3.ChangeDutyCycle(kin.convert_to_pwm(abs(speed)))
    else:
        pwm_3.ChangeDutyCycle(0)
        pwm_6.ChangeDutyCycle(kin.convert_to_pwm(abs(speed)))


def clear_motors():
    pwm_1.ChangeDutyCycle(0)
    pwm_2.ChangeDutyCycle(0)
    pwm_3.ChangeDutyCycle(0)
    pwm_4.ChangeDutyCycle(0)
    pwm_5.ChangeDutyCycle(0)
    pwm_6.ChangeDutyCycle(0)


def main():
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s.bind(("0.0.0.0", 3000))
    s.listen()
    conn, addr = s.accept()
    try:
        v_x = 0
        v_y = 0
        omega = 0
        while True:
            data = conn.recv(8)

            if data:
                print("Data Available")
                msg = data.decode()
                msg = msg[0]
                print(msg)
                if msg == "w":
                    v_y += 0.01
                elif msg == "a":
                    v_x -= 0.01
                elif msg == "d":
                    v_x += 0.01
                elif msg == "s":
                    v_y -= 0.01
                elif msg == "z":
                    omega += 0.01
                elif msg == "x":
                    omega += 0.01
                else:
                    v_x = 0
                    v_y = 0
                    omega = 0
                    clear_motors()
                speeds = kin.fk(omega, v_x, v_y)
                print(speeds)
                set_motor_1(speeds[0])
                set_motor_2(speeds[1])
                set_motor_3(speeds[2])
            else:
                v_x = 0
                v_y = 0
                omega = 0
                clear_motors()
            time.sleep(0.1)

    except Exception as e:
        print(e)
        print("Stopping motor...")
        pwm_1.stop()
        pwm_2.stop()
        pwm_3.stop()
        GPIO.cleanup()
        conn.close()


if __name__ == "__main__":
    main()
