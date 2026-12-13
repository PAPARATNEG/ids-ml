    public int expireIdleFlows(long cutoffMicros) {
        int before = currentFlows.size();
        currentFlows.values().removeIf(flow -> finishIdleFlow(flow, cutoffMicros));
        return before - currentFlows.size();
    }

    public boolean expireIdleFlow(BasicPacketInfo packet, long cutoffMicros) {
        String id = packet.fwdFlowId();
        BasicFlow flow = currentFlows.get(id);
        if (flow == null) {
            id = packet.bwdFlowId();
            flow = currentFlows.get(id);
        }
        if (!finishIdleFlow(flow, cutoffMicros)) {
            return false;
        }
        currentFlows.remove(id);
        return true;
    }

    private boolean finishIdleFlow(BasicFlow flow, long cutoffMicros) {
        if (flow == null || flow.getLastSeen() > cutoffMicros) {
            return false;
        }
        if (flow.getProtocol() == ProtocolEnum.TCP) {
            updateTcpCxnDuration(flow);
        }
        if (mListener != null) {
            mListener.onFlowGenerated(flow);
        } else {
            finishedFlows.put(getFlowCount(), flow);
        }
        return true;
    }
