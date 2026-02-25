import numpy as np
import os, sys
from grand.dataio.event_trees import TEfield, TShower 
from grand.dataio.run_trees import TRun, TRunEfieldSim
from scipy.signal import hilbert, butter, filtfilt

# ============================================================
# PARAMETERS
# ============================================================
EFIELD_FILE      = sys.argv[1]   # Path to TEfield ROOT file
RUN_FILE         = sys.argv[2]   # Path to TRun ROOT file
SHOWER_FILE      = sys.argv[3]   # Path to TShower ROOT file
RUN_EFIELD_FILE  = sys.argv[4]   # Path to TRunEfieldSim ROOT file
OUTPUT_DIR       = sys.argv[5]   # Directory where output txt files are written

AMP_THRESHOLD    = 66.0          # µV/m, minimum peak amplitude to keep an antenna
ANTENNA_MIN_NB   = 5             # Minimum number of antennas above threshold to keep the event
FREQ_LOW         = 50e6          # Hz, lower cut frequency of bandpass filter
FREQ_HIGH        = 200e6         # Hz, upper cut frequency of bandpass filter
CORE_ALTITUDE    = 1264.0        # m, ZHAireS altitude correction

# ============================================================

# Open input ROOT trees
tefield        = TEfield(EFIELD_FILE)
tshower        = TShower(SHOWER_FILE)
trun           = TRun(RUN_FILE)
trun_efieldsim = TRunEfieldSim(RUN_EFIELD_FILE)

# Read run-level information (assume single run: run_number = 0)
run_number = 0
trun.get_run(run_number)
trun_efieldsim.get_run(run_number)
t_pre = trun_efieldsim.t_pre  # ns, pre-trigger time

# Create output directory if it does not exist
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================
# Writing functions — same format as original code
# ============================================================

def write_coord_antennas(filename, recons):
    """Write antenna coordinates: event_id x y z du_id"""
    with open(filename, 'a') as f:
        for i in range(recons.shape[1]):
            f.write(
                f"{int(recons[0, i])} {recons[1, i]} {recons[2, i]} "
                f"{recons[3, i]} {int(recons[6, i])}\n"
            )

def write_coinc_table(filename, recons):
    """Write coincidence table: event_id peak_time peak_amp du_id"""
    with open(filename, 'a') as f:
        for i in range(recons.shape[1]):
            f.write(
                f"{int(recons[0, i])} {recons[4, i]} {recons[5, i]} "
                f"{int(recons[6, i])}\n"
            )

def write_input_simu(filename, simu):
    """Write simulation input in the same format as the original WriteInputSimu"""
    with open(filename, 'a') as f:
        for i in range(simu.shape[1]):
            f.write(
                f" {simu[0, i]} {simu[1, i]} {simu[2, i]} {simu[3, i]}"
                f" {simu[4, i]} {simu[5, i]} {simu[6, i]} {simu[7, i]}"
                f" {simu[8, i]} {simu[9, i]} {simu[10, i]} {simu[11, i]}"
                f" {simu[12, i]} {simu[13, i]} {simu[14, i]} {simu[15, i]}"
                f" {simu[16, i]} {simu[17, i]} \n"
            )


# ============================================================
# Main loop over events
# ============================================================
events          = tefield.get_list_of_events()  # list of (event_id, run_id)
recons_list     = []   # will store per-antenna reconstructed info
simu_list       = []   # will store per-event simulation parameters
total_events    = len(events)
rejected_count  = 0

print(f"Number of events to process: {total_events}\n")

for i_evt, (event_id, run_id) in enumerate(events):
    print(f"Processing event {i_evt}/{total_events}...")
    tefield.get_event(event_id, run_id)
    tshower.get_event(event_id, run_id)

    # Shower information
    zenith         = tshower.zenith
    azimuth        = tshower.azimuth
    energy_primary = tshower.energy_primary * 1e-9  # GeV -> EeV
    energy_em      = tshower.energy_em * 1e-9       # GeV -> EeV
    xmax_shc       = np.array(tshower.xmax_pos_shc) # xmax position in shower coordinates
    shower_core    = np.array(tshower.shower_core_pos)
    xmax_gram      = tshower.xmax_grams
    primary_type   = tshower.primary_type

    # Altitude corrections for ZHAireS
    shower_core[2] += CORE_ALTITUDE
    xmax_shc[0:2]  += shower_core[0:2]
    xmax_distance   = np.linalg.norm(xmax_shc)

    # Antenna positions
    n_antennas_total = tefield.du_count
    du_indices       = tefield.get_dus_indices_in_run(trun)
    du_positions     = np.asarray(trun.du_xyz)[du_indices]
    x_ant, y_ant, z_ant = du_positions.T
    z_ant           += CORE_ALTITUDE  # altitude correction

    # Timing information
    dt_ns = np.asarray(trun.t_bin_size)[du_indices]
    t0_ns = (
        (np.asarray(tefield.du_seconds) - tshower.core_time_s) * 1e9
        - tshower.core_time_ns
        + np.asarray(tefield.du_nanoseconds)
    )

    # Electric field traces: shape (n_antennas, 3, n_samples)
    traces = np.array(tefield.trace)

    peak_amplitudes   = np.zeros(n_antennas_total)
    peak_times_s      = np.zeros(n_antennas_total)
    du_ids            = np.array(list(tefield.du_id))

    # Loop over antennas and compute peak of the filtered envelope
    for i_ant in range(n_antennas_total):
        dt_s  = dt_ns[i_ant] * 1e-9
        fs    = 1.0 / dt_s                       # sampling frequency (Hz)
        # Total field magnitude
        E_mod = np.sqrt(
            traces[i_ant, 0]**2
            + traces[i_ant, 1]**2
            + traces[i_ant, 2]**2
        )
        # Band-pass filter in [FREQ_LOW, FREQ_HIGH]
        b, a   = butter(5, [FREQ_LOW, FREQ_HIGH], btype='band', fs=fs)
        E_filt = filtfilt(b, a, E_mod)
        # Envelope via Hilbert transform
        envelope = np.abs(hilbert(E_filt))

        idx_max              = np.argmax(envelope)
        peak_amplitudes[i_ant] = envelope[idx_max]

        t_trace_ns           = np.arange(traces.shape[-1]) * dt_ns[i_ant] - t_pre
        peak_times_s[i_ant]  = (t_trace_ns[idx_max] + t0_ns[i_ant]) * 1e-9

    # Select antennas above amplitude threshold
    selected = peak_amplitudes >= AMP_THRESHOLD

    # Keep event only if enough antennas are above threshold
    if np.sum(selected) >= ANTENNA_MIN_NB:

        # recons: rows = [event_id, x, y, z, peak_time, peak_amp, du_id]
        recons_list.append(np.array([
            np.repeat(event_id, np.sum(selected)),      # 0 - event_id
            x_ant[selected],                            # 1 - x
            y_ant[selected],                            # 2 - y
            z_ant[selected],                            # 3 - z
            peak_times_s[selected],                     # 4 - peak_time (s)
            peak_amplitudes[selected],                  # 5 - peak_amp (µV/m)
            du_ids[selected],                           # 6 - true du_id
        ]))

        # simu: same order as original WriteInputSimu
        simu_list.append([
            event_id, zenith, azimuth, energy_primary, energy_em,
            primary_type, xmax_distance, xmax_gram,
            xmax_shc[0], xmax_shc[1], xmax_shc[2],
            shower_core[0], shower_core[1], shower_core[2],
            CORE_ALTITUDE, int(np.sum(selected)),
            AMP_THRESHOLD, ANTENNA_MIN_NB,
        ])
    else:
        rejected_count += 1
        print(
            f"Event {event_id} rejected: {np.sum(selected)} antennas above "
            f"threshold (amp={AMP_THRESHOLD} µV/m, min_antennas={ANTENNA_MIN_NB})."
        )

print(
    f"Number of events with fewer than {ANTENNA_MIN_NB} antennas above "
    f"{AMP_THRESHOLD} µV/m: {rejected_count} / {total_events}"
)


# ============================================================
# Export
# ============================================================
recons = np.concatenate(recons_list, axis=1)
simu   = np.array(simu_list, dtype=object).T

write_coord_antennas(OUTPUT_DIR + "coord_antennas.txt", recons)
write_coinc_table(   OUTPUT_DIR + "Rec_coinctable.txt", recons)
write_input_simu(    OUTPUT_DIR + "input_simus.txt",    simu)

print(f"\nTotal coincidences exported: {total_events}")
print(f"Files written to: {OUTPUT_DIR}")
