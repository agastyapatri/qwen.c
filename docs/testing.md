Much of modern cryptography rests on maths problems whose solutions are easy to verify but very hard to find. RSA relies on factoring large numbers, and ECC on the elliptic-curve discrete logarithm problem. Both problems are in NP, and nobody knows a polynomial-time algorithm for either on a classical computer. A large enough quantum computer could solve both efficiently. This month, US agencies urged a faster move to post-quantum cryptography after AI companies disclosed discoveries affecting some of the cryptography in use today.

There are two ways forward. Post-Quantum Cryptography (PQC) swaps in maths problems believed to be hard even for quantum computers. Quantum Key Distribution (QKD) uses physics to secure the key exchange.

Discrete-variable QKD (DV-QKD) does this elegantly. Measuring a single photon disturbs it, so any attempt at interception shows up on the link itself. The two ends compare a sample of what was sent and received, and if the error rate is too high, they throw the key away before encrypting any data with it.

Indian teams have taken QKD from lab demos to live trials. This year, QNu Labs demonstrated a 1,000 km fibre network under the National Quantum Mission, followed by a 5.56 km free-space link with BISAG-N and IIT Gandhinagar. Even so, selling QKD hardware to the military alone remains a capped market, slowed by 2–3 year certification cycles and the high cost of relay infrastructure.

@Akshar S. Jayarao and I would love to meet people in India building in quantum communication, photonics and cryogenics. We want to learn what it takes to scale beyond defence.
