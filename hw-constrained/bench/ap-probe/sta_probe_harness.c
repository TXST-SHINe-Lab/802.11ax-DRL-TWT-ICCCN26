/*
 * Userspace harness for sta_probe.h: the same arithmetic the AP runs, fed from a text file.
 *
 * Input, one frame per line:  ts_us flags preamble bw_idx mcs nss_idx sgi hex_mpdu
 * Output: exactly what the AP's debugfs file sta_probe prints (morse_mac_sta_probe_dump in
 * mac.c), so one parser reads both and these tests exercise it.
 *
 * SPDX-License-Identifier: GPL-2.0-or-later
 */
#include <stdio.h>
#include <stdlib.h>
#include "sta_probe.h"

#define TAB 32

int main(int argc, char **argv)
{
	static struct sta_probe_ent tab[TAB];
	struct sta_probe_glob g;
	FILE *f = argc > 1 ? fopen(argv[1], "r") : stdin;
	char hex[8192];
	unsigned long long ts;
	unsigned int flags, pre, bw, mcs, nss, sgi;
	int i;

	if (!f)
		return 2;
	memset(&g, 0, sizeof(g));
	while (fscanf(f, "%llu %u %u %u %u %u %u %8191s", &ts, &flags, &pre, &bw, &mcs, &nss,
		      &sgi, hex) == 8) {
		static u8 buf[4096];
		struct sta_probe_rx rx = { flags, ts, (u8)pre, (u8)bw, (u8)mcs, (u8)nss, (u8)sgi };
		u32 n = 0;

		for (i = 0; hex[i] && hex[i + 1] && n < sizeof(buf); i += 2) {
			unsigned int b;

			sscanf(hex + i, "%2x", &b);
			buf[n++] = (u8)b;
		}
		if (hex[0] == '-')
			n = 0;
		sta_probe_record(tab, TAB, &g, buf, n, &rx);
	}
	/* exactly the format of the AP's debugfs file (morse_mac_sta_probe_dump in mac.c) */
	printf("# driver build harness\n");
	printf("# sta_probe 1 frames %llu ndp %llu beacons %llu pv1 %llu no_addr %llu "
	       "table_full %llu clock_us %llu\n",
	       (unsigned long long)g.frames, (unsigned long long)g.ndp,
	       (unsigned long long)g.beacons, (unsigned long long)g.pv1,
	       (unsigned long long)g.no_addr, (unsigned long long)g.table_full,
	       (unsigned long long)g.clock_us);
	printf("# mac good err airtime_us last_rx_us bsr_be qs_frames data null mgmt ctrl "
	       "retries ppdus mpdus untimed unique gaps last_rate(preamble/bw/mcs/sgi)\n");
	for (i = 0; i < TAB; i++) {
		const struct sta_probe_ent *e = &tab[i];

		if (!e->used)
			continue;
		printf("%02x:%02x:%02x:%02x:%02x:%02x %u %u %llu %llu %d %u %u %u %u %u %u %u %u %u "
		       "%u %u %u/%u/%u/%u\n",
		       e->addr[0], e->addr[1], e->addr[2], e->addr[3], e->addr[4], e->addr[5],
		       e->good, e->err,
		       (unsigned long long)(e->airtime_us + sta_probe_open_us(e)),
		       (unsigned long long)e->last_rx_us, (int)e->bsr_be, e->qs_frames,
		       e->data, e->null, e->mgmt, e->ctrl, e->retries,
		       e->ppdus + e->open, e->mpdus_in_ppdus + (e->open ? e->open_n : 0),
		       e->untimed, sta_probe_unique(e), sta_probe_gaps(e),
		       e->last_pre, e->last_bw, e->last_mcs, e->last_sgi);
	}
	return 0;
}
