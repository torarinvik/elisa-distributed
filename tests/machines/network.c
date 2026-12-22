/* Makes the network of this machine slow, narrow or dead, as `tc qdisc replace dev DEVICE root netem` would, so that
   the tests need no tool from outside.

   network DEVICE DELAY_MICROSECONDS BYTES_A_SECOND LOSS_PERCENT [PROGRAM ARGUMENTS...]

   All of it applies to what this machine sends. A rate of 0 leaves the network as fast as it is. Where a program is
   given, it runs in this one's place afterwards. */
#include <linux/pkt_sched.h>
#include <linux/rtnetlink.h>
#include <net/if.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <unistd.h>

typedef struct {
    struct nlmsghdr header;
    struct tcmsg discipline;
    char options[512];
} Request;

/* Adds an option of KIND after what REQUEST holds, and returns it. */
static struct rtattr *added(Request *request, unsigned short kind, const void *data, size_t size) {
    struct rtattr *option = (struct rtattr *)((char *)request + NLMSG_ALIGN(request->header.nlmsg_len));
    option->rta_type = kind;
    option->rta_len = (unsigned short)RTA_LENGTH(size);
    if (size > 0) memcpy(RTA_DATA(option), data, size);
    request->header.nlmsg_len = (uint32_t)(NLMSG_ALIGN(request->header.nlmsg_len) + RTA_ALIGN(option->rta_len));
    return option;
}

int main(int count, char **arguments) {
    if (count < 5) return 2;
    uint64_t rate = strtoull(arguments[3], NULL, 10);
    /* The kernel's old field counts the delay in ticks of 64 ns, and holds 268 s of them. */
    struct tc_netem_qopt netem = {.latency = (uint32_t)(strtoull(arguments[2], NULL, 10) * 1000 / 64), .limit = 100000,
                                  .loss = (uint32_t)(4294967295.0 * atof(arguments[4]) / 100)};
    struct tc_netem_rate narrow = {.rate = (uint32_t)rate};
    Request request = {.header = {.nlmsg_len = NLMSG_LENGTH(sizeof(struct tcmsg)), .nlmsg_type = RTM_NEWQDISC,
                                  .nlmsg_flags = NLM_F_REQUEST | NLM_F_ACK | NLM_F_CREATE | NLM_F_REPLACE},
                       .discipline = {.tcm_family = AF_UNSPEC, .tcm_ifindex = (int)if_nametoindex(arguments[1]),
                                      .tcm_parent = TC_H_ROOT}};
    added(&request, TCA_KIND, "netem", 6);
    struct rtattr *options = added(&request, TCA_OPTIONS, &netem, sizeof netem);
    if (rate > 0) added(&request, TCA_NETEM_RATE, &narrow, sizeof narrow);
    options->rta_len = (unsigned short)((char *)&request + request.header.nlmsg_len - (char *)options);
    struct {
        struct nlmsghdr header;
        struct nlmsgerr error;
        char rest[1024];
    } answer = {0};
    int kernel = socket(AF_NETLINK, SOCK_RAW, NETLINK_ROUTE);
    if (kernel < 0 || send(kernel, &request, request.header.nlmsg_len, 0) < 0 || recv(kernel, &answer, sizeof answer, 0) < 0) {
        perror("network");
        return 1;
    }
    if (answer.error.error != 0) {
        fprintf(stderr, "network: %s\n", strerror(-answer.error.error));
        return 1;
    }
    close(kernel);
    if (count == 5) return 0;
    execv(arguments[5], arguments + 5);
    perror(arguments[5]);
    return 1;
}
