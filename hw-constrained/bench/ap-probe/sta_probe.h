/*
 * LOCAL ADDITION: per-station receive probe for the AP (EE 7331 TWT agent inputs).
 *
 * SPDX-License-Identifier: GPL-2.0-or-later
 *
 * Measures, at the AP and per transmitting station, the quantities the TWT agent was trained
 * on in ns-3 (twt-trace-callbacks.cc), from the frames the chip hands the host:
 *
 *   input  ns-3 definition                                  here
 *   -----  -----------------------------------------------  --------------------------------
 *     1    last Queue Size the STA reported for TID 0/3     QoS Control bit 4 set: bits 8-15
 *          (bsr_queue_ac_be, bytes)                         x 256 octets, TID 0 or 3
 *     2    sum of the STA's PPDU durations                  each PPDU timed from its S1G RX
 *          (airtime_used_us)                                vector (preamble, BW, MCS, NSS, GI)
 *     3    MPDUs from the STA the AP failed to receive      frames the chip delivers with
 *          (fcs_error_count)                                MORSE_RX_STATUS_FLAGS_ERROR
 *     4    MPDUs from the STA the AP received               frames without that flag
 *          (rx_fragment_count)
 *     5    time of the STA's last received frame            rx_timestamp_us of the last one
 *          (last_rx_timestamp_us)                           (the chip's microsecond counter)
 *
 * plus the counts that say how far to trust them: frames by kind, retries, PPDUs and their
 * MPDUs, distinct MSDUs and the sequence numbers that never arrived.
 *
 * This file is pure arithmetic on the bytes of one frame and its RX status: no allocation, no
 * locking, no kernel API. mac.c includes it inside its own lock; the userspace test harness
 * includes it unchanged, which is how the arithmetic is checked against the Python probe.
 */
#ifndef _MORSE_STA_PROBE_H_
#define _MORSE_STA_PROBE_H_

#ifdef __KERNEL__
#include <linux/types.h>
#include <linux/string.h>
#else
#include <stdint.h>
#include <string.h>
typedef uint8_t u8;
typedef uint16_t u16;
typedef uint32_t u32;
typedef uint64_t u64;
typedef int32_t s32;
#endif

#define STA_PROBE_SEQ_MOD	4096
#define STA_PROBE_SEQ_WINDOW	64	/* a copy or late retry is at most this far behind */
#define STA_PROBE_TIDS		9	/* TIDs 0-7, and slot 8 for non-QoS data */

/* RX status flags (skb_header.h, enum morse_rx_status_flags) */
#define STA_PROBE_RX_ERROR	(1u << 0)
#define STA_PROBE_RX_FCS_INCL	(1u << 2)
#define STA_PROBE_RX_AMPDU	(1u << 4)
#define STA_PROBE_RX_NDP	(1u << 7)

/* enum morse_rate_preamble */
#define STA_PROBE_PRE_S1G_LONG	0
#define STA_PROBE_PRE_S1G_SHORT	1
#define STA_PROBE_PRE_S1G_1M	2

/* What the hook in mac.c reads out of struct morse_skb_rx_status. */
struct sta_probe_rx {
	u32 flags;
	u64 ts_us;		/* rx_timestamp_us */
	u8 preamble;		/* morse_ratecode_preamble_get() */
	u8 bw_idx;		/* morse_ratecode_bw_index_get(): 0..4 = 1, 2, 4, 8, 16 MHz */
	u8 mcs;			/* morse_ratecode_mcs_index_get() */
	u8 nss_idx;		/* morse_ratecode_nss_index_get(): 0 = one stream */
	u8 sgi;			/* morse_ratecode_sgi_get() */
};

struct sta_probe_seq {
	u16 last;
	u8 valid;
	u64 seen;		/* bit d set: number (last - d) was heard */
	u32 unique;
	u32 gaps;
};

struct sta_probe_ent {
	u8 addr[6];
	u8 used;
	/* the agent's inputs */
	u32 good;		/* input 4 */
	u32 err;		/* input 3 */
	u64 airtime_us;		/* input 2, closed PPDUs */
	u64 last_rx_us;		/* input 5 */
	s32 bsr_be;		/* input 1, -1 until a station reports it */
	/* how far to trust them */
	u32 data, null, mgmt, ctrl, retries, frag_nonzero, qs_frames;
	u32 ppdus, untimed, mpdus_in_ppdus;
	struct sta_probe_seq seq[STA_PROBE_TIDS];
	u8 last_pre, last_bw, last_mcs, last_sgi;
	/* the PPDU still being received: subframes of one A-MPDU share its timestamp */
	u8 open, open_pre, open_bw, open_mcs, open_nss, open_sgi;
	u16 open_n;
	u32 open_psdu, open_last_len;
	u64 open_ts;
};

struct sta_probe_glob {
	u64 frames, ndp, beacons, pv1, no_addr, table_full;
	u64 clock_us;		/* the latest rx_timestamp_us seen: "now" on the chip's counter */
};

/* --- S1G PPDU duration (IEEE 802.11-2020 clause 23), integer arithmetic ----------------- */

static inline u32 sta_probe_preamble_us(u8 preamble, u8 nss)
{
	u32 n_ltf = (nss == 1) ? 1 : (nss == 2) ? 2 : 4;

	if (preamble == STA_PROBE_PRE_S1G_1M)		/* STF 4 + LTF1 4 + SIG 6 symbols */
		return 160 + 160 + 240 + 40 * (n_ltf - 1);
	if (preamble == STA_PROBE_PRE_S1G_SHORT)	/* STF 2 + LTF1 2 + SIG 2 symbols */
		return 80 + 80 + 80 + 40 * (n_ltf - 1);
	/* S1G_LONG: STF 2 + LTF1 2 + SIG-A 2, D-STF 1, D-LTF x N_LTF, SIG-B 1 */
	return 80 + 80 + 80 + 40 + 40 * n_ltf + 40;
}

/* Data bits per symbol, or 0 for a combination the standard does not define. */
static inline u32 sta_probe_ndbps(u8 bw_idx, u8 mcs, u8 nss)
{
	static const u32 n_sd[5] = { 24, 52, 108, 234, 468 };
	/* bits per subcarrier, coding rate numerator, denominator; MCS10 = MCS0 sent twice */
	static const u8 rate[11][3] = {
		{1, 1, 2}, {2, 1, 2}, {2, 3, 4}, {4, 1, 2}, {4, 3, 4}, {6, 2, 3},
		{6, 3, 4}, {6, 5, 6}, {8, 3, 4}, {8, 5, 6}, {1, 1, 4},
	};
	u32 num;

	if (bw_idx > 4 || mcs > 10 || nss < 1 || nss > 4 || (mcs == 10 && bw_idx != 0))
		return 0;
	num = n_sd[bw_idx] * rate[mcs][0] * rate[mcs][1] * nss;
	if (num % rate[mcs][2])
		return 0;
	return num / rate[mcs][2];
}

/* TXTIME = preamble + N_SYM x T_SYM, N_SYM = ceil((8 L + 8 SERVICE + 6 tail) / N_DBPS);
 * 0 when the rate cannot be timed (not S1G, or an undefined MCS/BW/NSS).
 */
static inline u32 sta_probe_txtime_us(u32 psdu, u8 preamble, u8 bw_idx, u8 mcs, u8 nss_idx, u8 sgi)
{
	u8 nss = nss_idx + 1;
	u32 ndbps;

	if (preamble > STA_PROBE_PRE_S1G_1M)
		return 0;
	ndbps = sta_probe_ndbps(bw_idx, mcs, nss);
	if (!ndbps)
		return 0;
	return sta_probe_preamble_us(preamble, nss) +
	       ((8 * psdu + 8 + 6 + ndbps - 1) / ndbps) * (sgi ? 36 : 40);
}

/* --- sequence numbers ------------------------------------------------------------------ */

static inline void sta_probe_seq_add(struct sta_probe_seq *t, u16 seq)
{
	u32 adv, d;

	seq &= STA_PROBE_SEQ_MOD - 1;
	if (!t->valid) {
		t->valid = 1;
		t->last = seq;
		t->seen = 1;
		t->unique = 1;
		return;
	}
	adv = (seq - t->last) & (STA_PROBE_SEQ_MOD - 1);
	if (adv == 0)
		return;				/* a copy of the newest */
	if (adv < STA_PROBE_SEQ_MOD / 2) {	/* ahead: a new MSDU, the numbers between skipped */
		t->unique++;
		t->gaps += adv - 1;
		t->seen = (adv >= STA_PROBE_SEQ_WINDOW) ? 1 : ((t->seen << adv) | 1);
		t->last = seq;
		return;
	}
	d = STA_PROBE_SEQ_MOD - adv;		/* behind by d */
	if (d >= STA_PROBE_SEQ_WINDOW || (t->seen >> d) & 1)
		return;				/* a copy, or too old to be anything else */
	t->seen |= (u64)1 << d;			/* late, never heard: no longer a gap */
	t->unique++;
	if (t->gaps)
		t->gaps--;
}

/* --- PPDUs: subframes of one A-MPDU share its rx_timestamp_us -------------------------- */

static inline void sta_probe_close(struct sta_probe_ent *e)
{
	u32 t;

	if (!e->open)
		return;
	t = sta_probe_txtime_us(e->open_psdu, e->open_pre, e->open_bw, e->open_mcs,
				e->open_nss, e->open_sgi);
	e->ppdus++;
	e->mpdus_in_ppdus += e->open_n;
	if (t)
		e->airtime_us += t;
	else
		e->untimed++;
	e->open = 0;
}

/* Air time of the PPDU still open, without closing it (for a read in the middle of one). */
static inline u32 sta_probe_open_us(const struct sta_probe_ent *e)
{
	if (!e->open)
		return 0;
	return sta_probe_txtime_us(e->open_psdu, e->open_pre, e->open_bw, e->open_mcs,
				   e->open_nss, e->open_sgi);
}

/* An A-MPDU subframe is a 4-octet delimiter, the MPDU, and padding to 4 octets except after
 * the last one; a frame received outside an A-MPDU is its own PSDU.
 */
static inline void sta_probe_ppdu_add(struct sta_probe_ent *e, const struct sta_probe_rx *rx,
				      u32 mpdu_len)
{
	int ampdu = !!(rx->flags & STA_PROBE_RX_AMPDU);

	if (e->open && (!ampdu || e->open_ts != rx->ts_us))
		sta_probe_close(e);
	if (!e->open) {
		e->open = 1;
		e->open_ts = rx->ts_us;
		e->open_pre = rx->preamble;
		e->open_bw = rx->bw_idx;
		e->open_mcs = rx->mcs;
		e->open_nss = rx->nss_idx;
		e->open_sgi = rx->sgi;
		e->open_n = 0;
		e->open_psdu = 0;
	} else {
		e->open_psdu += (4 - ((4 + e->open_last_len) & 3)) & 3;	/* pad the previous */
	}
	e->open_psdu += (ampdu ? 4 : 0) + mpdu_len;
	e->open_last_len = mpdu_len;
	e->open_n++;
	if (!ampdu)
		sta_probe_close(e);
}

/* --- one frame -------------------------------------------------------------------------- */

static inline struct sta_probe_ent *sta_probe_lookup(struct sta_probe_ent *tab, int n,
						     const u8 *addr, struct sta_probe_glob *g)
{
	int i, free_slot = -1;

	for (i = 0; i < n; i++) {
		if (tab[i].used && !memcmp(tab[i].addr, addr, 6))
			return &tab[i];
		if (!tab[i].used && free_slot < 0)
			free_slot = i;
	}
	if (free_slot < 0) {
		g->table_full++;
		return NULL;
	}
	memset(&tab[free_slot], 0, sizeof(tab[free_slot]));
	memcpy(tab[free_slot].addr, addr, 6);
	tab[free_slot].used = 1;
	tab[free_slot].bsr_be = -1;
	return &tab[free_slot];
}

/* Account one frame as the chip delivered it: data/len are the 802.11 MPDU before any of
 * the driver's conversions, rx its RX status.
 */
static inline void sta_probe_record(struct sta_probe_ent *tab, int n, struct sta_probe_glob *g,
				    const u8 *data, u32 len, const struct sta_probe_rx *rx)
{
	struct sta_probe_ent *e;
	u16 fc;
	u8 type, sub, fl;
	int bad = !!(rx->flags & STA_PROBE_RX_ERROR);

	g->frames++;
	if (rx->ts_us > g->clock_us)
		g->clock_us = rx->ts_us;
	if (rx->flags & STA_PROBE_RX_NDP) {	/* no MAC header: NDP ACK / BA / PS-Poll */
		g->ndp++;
		return;
	}
	if (len < 2)
		return;
	fc = (u16)(data[0] | (data[1] << 8));
	if (fc & 3) {				/* PV1 short header (enable_pv1 is off by default) */
		g->pv1++;
		return;
	}
	type = (fc >> 2) & 3;
	sub = (fc >> 4) & 0xF;
	fl = fc >> 8;
	if (type == 3) {			/* extension: S1G beacons */
		g->beacons++;
		return;
	}
	if (len < 16) {				/* ACK, CTS: no transmitter address */
		g->no_addr++;
		return;
	}
	e = sta_probe_lookup(tab, n, data + 10, g);
	if (!e)
		return;

	/* the station sent this frame whether or not it arrived intact: its air time counts */
	sta_probe_ppdu_add(e, rx, len + ((rx->flags & STA_PROBE_RX_FCS_INCL) ? 0 : 4));
	if (bad) {
		e->err++;
		return;
	}
	e->good++;
	e->last_rx_us = rx->ts_us;
	e->last_pre = rx->preamble;
	e->last_bw = rx->bw_idx;
	e->last_mcs = rx->mcs;
	e->last_sgi = rx->sgi;
	if (type == 0) {
		e->mgmt++;
	} else if (type == 1) {
		e->ctrl++;
	} else {				/* data */
		int qos = !!(sub & 0x8), payload = (sub != 4 && sub != 12);
		u32 hdr = 24 + (((fl & 3) == 3) ? 6 : 0);
		u16 sc = 0, qc = 0;

		if (payload)
			e->data++;
		else
			e->null++;
		if (fl & 0x08)
			e->retries++;
		if (len >= 24)
			sc = (u16)(data[22] | (data[23] << 8));
		if (sc & 0xF)
			e->frag_nonzero++;
		if (qos && len >= hdr + 2) {
			qc = (u16)(data[hdr] | (data[hdr + 1] << 8));
			/* non-AP STA: bit 4 = 1 means bits 8-15 hold the queue size (255 = unknown) */
			if ((qc & 0x10) && ((qc >> 8) & 0xFF) != 255) {
				e->qs_frames++;
				if ((qc & 0xF) == 0 || (qc & 0xF) == 3)
					e->bsr_be = (s32)(((qc >> 8) & 0xFF) * 256);
			}
		}
		if (payload && len >= 24 && !(sc & 0xF))
			sta_probe_seq_add(&e->seq[qos ? (qc & 0x7) : 8], sc >> 4);
	}
}

static inline u32 sta_probe_unique(const struct sta_probe_ent *e)
{
	u32 i, s = 0;

	for (i = 0; i < STA_PROBE_TIDS; i++)
		s += e->seq[i].unique;
	return s;
}

static inline u32 sta_probe_gaps(const struct sta_probe_ent *e)
{
	u32 i, s = 0;

	for (i = 0; i < STA_PROBE_TIDS; i++)
		s += e->seq[i].gaps;
	return s;
}

#endif /* !_MORSE_STA_PROBE_H_ */
