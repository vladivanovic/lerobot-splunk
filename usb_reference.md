# USB Pinout Diagrams & Reference

## USB Type-A (Standard Host) - 4 Pin
**Common use:** Pi power, hub connections

| Pin | Color | Function |
|-----|-------|----------|
| 1   | Red   | VBUS (+5V) |
| 2   | White | D- (Data-) |
| 3   | Green | D+ (Data+) |
| 4   | Black | GND (Ground) |

**Diagram:**
```
     +----------------------+
     |        ____           |
     |       |    |          |
   ---+-------|    |--------+---  Pin 1: Red (VBUS)
     |       |____|          |   Pin 2: White (D-)
     |                       |   Pin 3: Green (D+)
   ---+-------              |--- Pin 4: Black (GND)
     |                       |
     +----------------------+
```

## USB Type-C (Male Plug) - 24 Pin (SuperSpeed USB 3.0)
**Common use:** Modern devices, PD power delivery

| Pin A | Pin B | Function |
|-------|-------|----------|
| A1    | B12   | GND (Ground) |
| A2    | B11   | SSTXp1 (SuperSpeed TX+) |
| A3    | B10   | SSTXn1 (SuperSpeed TX-) |
| A4    | B9    | VBUS (+5V Power) |
| A5    | B8    | CC1 (Configuration Channel) |
| A6    | B6    | D+ (USB 2.0 Data+) |
| A7    | B7    | D- (USB 2.0 Data-) |
| A8    | B8    | SBU2 (Sideband Use) |
| A9    | B9    | VBUS (+5V Power) |
| A10   | B2    | SSRXp1 (SuperSpeed RX+) |
| A11   | B3    | SSRXn1 (SuperSpeed RX-) |
| A12   | B1    | GND (Ground) |

**Diagram (viewed from front, pins up):**
```
       A         B
   +---+---+---+---+---+
   |   |   |   |   |   |  A1,B12 = GND
   | A2| A3| A4| A5| A6|  A2,B11 = SSTXp1
   |   |   |   |   |   |  A3,B10 = SSTXn1
   +---+---+---+---+---+  A4,B9 = VBUS
       |   |   |   |    A5,B8 = CC1
       |   |   |   |    A6,B6 = D+
       |   |   |   |    A7,B7 = D-
       |   |   |   |    A8,B8 = SBU
       |   |   |   |    A9,B9 = VBUS
       |   |   |   |  A10,B2 = SSRXp1
       |   |   |   |  A11,B3 = SSRXn1
       +---+---+---+  A12,B1 = GND
```

## USB 2.0 Data Lines (Simplified)
**What you need for basic power + data:**

| Function | USB-C Pin | USB-A Pin | Color (typical) |
|----------|-----------|-----------|-----------------|
| Power (VBUS) | A4, B9 | Pin 1 | Red |
| Ground | A1, B12, A12, B1 | Pin 4 | Black/White |
| Data D+ | A6 | Pin 3 | Green |
| Data D- | A7 | Pin 2 | White |

## Your Situation: USB-C to Lightning Cable

Since you have a **broken USB-C to Lightning cable**, here's the typical Lightning 5-pin wiring (from iFixit):

| Lightning Pin | Function | USB-C Equivalent |
|---------------|----------|------------------|
| Pin 1 | GND | USB-C GND (A1/B12) |
| Pin 2 | L0p (Data) | USB-C D+ (A6) or D- (A7) |
| Pin 3 | L0n (Data) | USB-C D- (A7) or D+ (A6) |
| Pin 5 | VCC (+5V) | USB-C VBUS (A4/B9) |
| Pin 4 | ID/Control | USB-C CC1 (A5/B8) |

**Typical USB-C to Lightning wire colors (from repair guides):**
- Red → VBUS (Pin 5/Lightning, Pin 4/A4 of USB-C)
- White → Data- (or D+ depending on orientation)
- Green → Data+ (or D- depending on orientation)
- Black/White → GND
- Blue → CC1/Configuration channel

## For Your Slip-steer Robot Project:

### Option 1: Power Pi + LiDAR from USB Power Bank
- **USB-C to USB-A cable**: Use a standard USB-C to USB-A cable
- **Pi**: Connect to USB-A port (5V power available)
- **LiDAR**: Connect via USB-C or USB-A depending on LiDAR model
- **Current draw**: Pi 4 ≈ 3A @ 5V (15W), LiDAR ≈ 1A @ 5V (5W)
- **Power bank**: 5V 3A+ output recommended

### Option 2: Modified USB-C Cable (what you're doing)
If repurposing your broken USB-C to Lightning cable:

1. **Identify wires** using a multimeter:
   - Red = VBUS (+5V)
   - Black/White = GND
   - Green/White = Data D+/D-

2. **For power-only**: Solder together:
   - VBUS from USB-C to VBUS where Pi/LiDAR connects
   - GND from USB-C to GND where Pi/LiDAR connects
   - Capacitate or ignore Data lines (D+, D-) if not needed

3. **For power + data**: Connect all four lines:
   - Red (VBUS) → Pi power input
   - Black/White (GND) → Pi GND
   - Green (D+) → Pi USB data (if needed for communication)
   - White (D-) → Pi USB data (if needed for communication)

### Option 3: Dedicated Power Lines Only
If you don't need data communication:
- **Cut and splice** only VBUS and GND lines
- **Cap or tape off** D+ and D- lines
- **Result**: Pure power delivery, no data transfer

## Safety Notes:
1. **Never connect VBUS between two hosts** (can damage devices)
2. **Use matching grounds** (connect all GND pins together)
3. **Add fuse protection** (500mA PPTC resettable fuse on VBUS line recommended)
4. **Verify polarity** before powering up (red to red, black to black)

## Recommended Power Bank Specs:
- **Output**: 5V 3A minimum (15W)
- **Capacity**: 10000mAh+ for full day of operation
- **Outputs**: USB-C PD + USB-A (for flexibility)
- **Example**: Anker PowerCore, RavPower, or similar

---

# Quick Reference Summary

| Component | Power Source | Connector Type |
|-----------|-------------|----------------|
| NVIDIA Orin (Jetson) | USB-C PD | USB-C to USB-C |
| Raspberry Pi 4 | 5V 3A | USB-A or USB-C |
| RPLidar A1/A2 | 5V 1A | USB-A or dedicated power |
| Picar 4WD Hat | 5V from Pi | GPIO/header |

**Your best approach**: Use a USB power bank with both USB-A and USB-C PD outputs. Connect Pi to USB-A, LiDAR to either (check its requirements), and splice if needed for your specific cable configuration.