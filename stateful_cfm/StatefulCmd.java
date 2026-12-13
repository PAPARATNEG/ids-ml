package cic.cs.unb.ca.ifm;

import cic.cs.unb.ca.flow.FlowMgr;
import cic.cs.unb.ca.jnetpcap.BasicPacketInfo;
import cic.cs.unb.ca.jnetpcap.FlowFeature;
import cic.cs.unb.ca.jnetpcap.FlowGenerator;
import cic.cs.unb.ca.jnetpcap.PacketReader;
import org.jnetpcap.PcapClosedException;

import java.io.BufferedReader;
import java.io.InputStreamReader;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;

public final class StatefulCmd {
    private static final String ADVANCE = "ADVANCE ";

    private final FlowGenerator generator;
    private final long idleTimeoutMicros;
    private long captureTimeMicros = -1;
    private long expiredFlows;
    private long acceptedPackets;

    private StatefulCmd(FlowGenerator generator, long idleTimeoutMicros) {
        this.generator = generator;
        this.idleTimeoutMicros = idleTimeoutMicros;
    }

    public static void main(String[] args) throws Exception {
        if (args.length < 1 || args.length > 2) {
            throw new IllegalArgumentException("Expected output directory and optional idle timeout in seconds");
        }
        long timeout = args.length == 2 ? Math.multiplyExact(Long.parseLong(args[1]), 1_000_000L) : 0;
        if (timeout < 0) {
            throw new IllegalArgumentException("Idle timeout must be nonnegative");
        }
        Path output = Files.createDirectories(Paths.get(args[0]));
        Path csv = output.resolve("stateful" + FlowMgr.FLOW_SUFFIX);
        if (Files.exists(csv)) {
            throw new IllegalArgumentException("Output already exists: " + csv);
        }

        FlowGenerator generator = new FlowGenerator(true, 120_000_000L, 5_000_000L);
        generator.addFlowListener(new Cmd.FlowListener("stateful", output.toString()));
        StatefulCmd session = new StatefulCmd(generator, timeout);

        try (BufferedReader input = new BufferedReader(
                new InputStreamReader(System.in, StandardCharsets.UTF_8))) {
            for (String line; (line = input.readLine()) != null; ) {
                session.process(line);
            }
        }

        long rows = generator.dumpLabeledCurrentFlow(csv.toString(), FlowFeature.getHeader());
        System.out.println("END remaining_flows=" + rows);
    }

    private void process(String line) {
        if (line.startsWith(ADVANCE)) {
            if (idleTimeoutMicros == 0) {
                throw new IllegalStateException("ADVANCE requires an idle timeout");
            }
            setCaptureTime(Long.parseLong(line.substring(ADVANCE.length())));
            int expired = expireIdleFlows();
            System.out.println("ADVANCED time_us=" + captureTimeMicros + " expired_flows=" + expired);
            return;
        }

        Path fragment = Paths.get(line);
        if (!Files.isRegularFile(fragment)) {
            throw new IllegalArgumentException("Invalid fragment: " + fragment);
        }
        long before = expiredFlows;
        long acceptedBefore = acceptedPackets;
        long packets = feed(fragment);
        if (idleTimeoutMicros > 0) {
            expireIdleFlows();
            System.out.println("IDLE " + fragment.getFileName() + " expired_flows=" + (expiredFlows - before));
        }
        long accepted = acceptedPackets - acceptedBefore;
        System.out.println("PACKETS " + fragment.getFileName() + " accepted=" + accepted
                + " discarded=" + (packets - accepted));
        System.out.println("FRAGMENT " + fragment.getFileName() + " packets=" + packets);
    }

    private void setCaptureTime(long timestampMicros) {
        if (timestampMicros < 0 || timestampMicros < captureTimeMicros) {
            throw new IllegalArgumentException("Capture time " + timestampMicros
                    + " is earlier than the current time " + captureTimeMicros);
        }
        captureTimeMicros = timestampMicros;
    }

    private int expireIdleFlows() {
        if (captureTimeMicros < 0) {
            return 0;
        }
        int expired = generator.expireIdleFlows(captureTimeMicros - idleTimeoutMicros);
        expiredFlows += expired;
        return expired;
    }

    private long feed(Path fragment) {
        try (PacketReader reader = new PacketReader(fragment.toString(), true, false)) {
            long packets = 0;
            while (true) {
                BasicPacketInfo packet;
                try {
                    packet = reader.nextPacket();
                } catch (PcapClosedException end) {
                    return packets;
                }
                if (packet != null) {
                    acceptedPackets++;
                    if (idleTimeoutMicros > 0) {
                        setCaptureTime(packet.getTimeStamp());
                        if (generator.expireIdleFlow(packet, captureTimeMicros - idleTimeoutMicros)) {
                            expiredFlows++;
                        }
                    }
                    generator.addPacket(packet);
                }
                packets++;
            }
        }
    }
}
