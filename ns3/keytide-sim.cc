// KeyTide system simulator (ns-3.48).
//
// Quantum layer : per-coherence-slot Gamma-Gamma gains, blockage process, Poisson counts per
//                 (basis, intensity, right/wrong) class, finite-key test on realised counts.
// Classical layer: TCP post-processing exchange over a contended 802.11n ad hoc cell.
// Key layer     : volatile pool, application rekeying, authentication pads, PUF reserve.
#include "ns3/applications-module.h"
#include "ns3/core-module.h"
#include "ns3/internet-module.h"
#include "ns3/mobility-module.h"
#include "ns3/network-module.h"
#include "ns3/wifi-module.h"

#include <array>
#include <cmath>
#include <deque>
#include <iostream>
#include <random>

using namespace ns3;
using Vec3 = std::array<double, 3>;

static double H2(double x)
{
    return (x <= 0 || x >= 1) ? 0.0 : -x * std::log2(x) - (1 - x) * std::log2(1 - x);
}

struct Counts
{
    Vec3 nx{}, mx{}, nz{}, mz{};
};

/// Finite-key length of Lim et al., PRA 89, 022307, Eqs. (1)-(5).
struct FiniteKey
{
    Vec3 mu, p;
    double epsSec, epsCor, fec;

    double Length(const Counts& c) const
    {
        const double lt = std::log(21 / epsSec);
        double tau0 = 0, tau1 = 0;
        for (int k = 0; k < 3; ++k)
        {
            tau0 += p[k] * std::exp(-mu[k]);
            tau1 += p[k] * std::exp(-mu[k]) * mu[k];
        }
        auto edge = [&](const Vec3& n, int k, int sign) {
            const double d = std::sqrt((n[0] + n[1] + n[2]) / 2 * lt);
            const double v = std::exp(mu[k]) / p[k] * (n[k] + sign * d);
            return sign < 0 ? std::max(v, 0.0) : v;
        };
        auto singles = [&](const Vec3& n) {
            const double s0 = std::max(
                tau0 * (mu[1] * edge(n, 2, -1) - mu[2] * edge(n, 1, 1)) / (mu[1] - mu[2]), 0.0);
            const double r = (mu[1] * mu[1] - mu[2] * mu[2]) / (mu[0] * mu[0]);
            const double s1 = tau1 * mu[0] *
                              (edge(n, 1, -1) - edge(n, 2, 1) - r * (edge(n, 0, 1) - s0 / tau0)) /
                              (mu[0] * (mu[1] - mu[2]) - mu[1] * mu[1] + mu[2] * mu[2]);
            return std::make_pair(s0, std::max(s1, 0.0));
        };
        auto [sx0, sx1] = singles(c.nx);
        auto sz1 = singles(c.nz).second;
        if (sx1 <= 1 || sz1 <= 1)
        {
            return 0;
        }
        const double vz1 = std::max(tau1 * (edge(c.mz, 1, 1) - edge(c.mz, 2, -1)) / (mu[1] - mu[2]), 0.0);
        const double r = std::clamp(vz1 / sz1, 1e-12, 0.5);
        const double arg = (sz1 + sx1) / (sz1 * sx1 * (1 - r) * r) * 441 / (epsSec * epsSec);
        const double gam = std::sqrt((sz1 + sx1) * (1 - r) * r / (sz1 * sx1 * std::log(2.0)) * std::log2(arg));
        const double phi = std::min(r + gam, 0.5);
        const double n = c.nx[0] + c.nx[1] + c.nx[2];
        const double e = (c.mx[0] + c.mx[1] + c.mx[2]) / n;
        const double ell = sx0 + sx1 * (1 - H2(phi)) - fec * n * H2(std::min(e, 0.5)) -
                           6 * std::log2(21 / epsSec) - std::log2(2 / epsCor);
        return std::max(ell, 0.0);
    }
};

/// Ordered reliable messages over one TCP direction.
class Pipe
{
  public:
    void Open(Ptr<Node> from, Ptr<Node> to, Ipv4Address dst, uint16_t port)
    {
        m_sink = Socket::CreateSocket(to, TcpSocketFactory::GetTypeId());
        m_sink->Bind(InetSocketAddress(Ipv4Address::GetAny(), port));
        m_sink->Listen();
        m_sink->SetAcceptCallback(MakeNullCallback<bool, Ptr<Socket>, const Address&>(),
                                  MakeCallback(&Pipe::Accept, this));
        m_tx = Socket::CreateSocket(from, TcpSocketFactory::GetTypeId());
        m_tx->SetSendCallback(MakeCallback(&Pipe::Writable, this));
        m_tx->Connect(InetSocketAddress(dst, port));
    }

    void Send(uint64_t bytes, std::function<void()> done)
    {
        bytes = std::max<uint64_t>(bytes, 1);
        total += bytes;
        m_pending += bytes;
        m_expect.push_back({bytes, std::move(done)});
        Push();
    }

    uint64_t total{0};

  private:
    void Accept(Ptr<Socket> s, const Address&)
    {
        s->SetRecvCallback(MakeCallback(&Pipe::Read, this));
    }

    void Writable(Ptr<Socket>, uint32_t)
    {
        Push();
    }

    void Push()
    {
        while (m_pending > 0)
        {
            const uint32_t room = m_tx->GetTxAvailable();
            const uint32_t n = std::min<uint64_t>({m_pending, room, 1400});
            if (n == 0 || m_tx->Send(Create<Packet>(n)) <= 0)
            {
                return;
            }
            m_pending -= n;
        }
    }

    void Read(Ptr<Socket> s)
    {
        while (Ptr<Packet> p = s->Recv())
        {
            uint64_t n = p->GetSize();
            if (n == 0)
            {
                return;
            }
            while (n > 0 && !m_expect.empty())
            {
                auto& head = m_expect.front();
                const uint64_t take = std::min(n, head.first);
                head.first -= take;
                n -= take;
                if (head.first == 0)
                {
                    auto cb = std::move(head.second);
                    m_expect.pop_front();
                    cb();
                }
            }
        }
    }

    Ptr<Socket> m_tx, m_sink;
    uint64_t m_pending{0};
    std::deque<std::pair<uint64_t, std::function<void()>>> m_expect;
};

enum AuthMode
{
    PER_MESSAGE = 0, ///< one Wegman-Carter pad per post-processing message, every attempt
    GATED = 1,       ///< two pads over the whole transcript, only after the test passed
    PQC = 2          ///< ML-DSA-65 signatures (computational), no pads
};

struct Params
{
    uint32_t nTx{1}, nRx{1}, slots{6};
    double tauC{0.0202}, alpha{2.80}, beta{3.99}, eta{3e-3}, y0{5e-7}, eMis{0.01}, clock{1e9};
    double mu1{0.7}, mu2{0.2}, mu3{2e-4}, p1{0.12}, p2{0.56}, qx{0.63};
    double epsSec{1e-10}, epsCor{1e-12}, fec{1.16};
    uint32_t ell{2048}, cap{8192}, rekey{256}, tag{128}, mode{GATED};
    double demand{4000};
    uint32_t pufBits{1752}, pufUnlocks{10};
    double clearMean{0}, blockMean{0}; // seconds; 0 disables blockage
    double jamDuty{0}, jamY0{0};
    uint32_t stations{4};
    double stationRate{1e6}, duration{300}, procRate{50e6};
    uint32_t seed{1};
};

class KeyTide
{
  public:
    KeyTide(const Params& p, Pipe* ab, Pipe* ba)
        : m(p),
          m_ab(ab),
          m_ba(ba),
          m_rng(p.seed),
          m_fk{{p.mu1, p.mu2, p.mu3}, {p.p1, p.p2, 1 - p.p1 - p.p2}, p.epsSec, p.epsCor, p.fec},
          m_pool(p.cap),
          m_unlocks(p.pufUnlocks)
    {
    }

    void Start()
    {
        if (m.clearMean > 0)
        {
            Simulator::Schedule(Seconds(Exp(m.clearMean)), &KeyTide::Toggle, this);
        }
        Simulator::Schedule(Seconds(m.tauC), &KeyTide::Slot, this);
        Simulator::Schedule(Seconds(m.rekey / m.demand), &KeyTide::Rekey, this);
    }

    void Report(double wall) const
    {
        auto q = m_lat;
        std::sort(q.begin(), q.end());
        auto at = [&](double f) { return q.empty() ? 0.0 : q[std::min<size_t>(q.size() - 1, f * q.size())]; };
        std::cout << "{\"blocks\":" << blocks << ",\"pass\":" << pass << ",\"starve\":" << starve
                  << ",\"first_starve\":" << firstStarve << ",\"denied\":" << denied << ",\"rekeys\":" << rekeys
                  << ",\"pads\":" << pads << ",\"pads_fail\":" << padsFail << ",\"unlocks_left\":" << m_unlocks
                  << ",\"dead_at\":" << deadAt << ",\"lat50\":" << at(0.5) << ",\"lat95\":" << at(0.95)
                  << ",\"classical_bytes\":" << m_ab->total + m_ba->total << ",\"spilled\":" << spilled
                  << ",\"events_wall\":" << wall << "}" << std::endl;
    }

    uint64_t blocks{0}, pass{0}, starve{0}, denied{0}, rekeys{0}, pads{0}, padsFail{0}, spilled{0};
    double firstStarve{-1}, deadAt{-1};

  private:
    double Exp(double mean)
    {
        return std::exponential_distribution<double>(1 / mean)(m_rng);
    }

    double Poisson(double mean)
    {
        return mean <= 0 ? 0.0 : double(std::poisson_distribution<int64_t>(mean)(m_rng));
    }

    void Toggle()
    {
        m_blocked = !m_blocked;
        Simulator::Schedule(Seconds(Exp(m_blocked ? m.blockMean : m.clearMean)), &KeyTide::Toggle, this);
    }

    void Slot()
    {
        std::gamma_distribution<double> ga(m.alpha, 1 / m.alpha), gb(m.beta, 1 / m.beta);
        const double y0 = m.y0 + (std::uniform_real_distribution<>()(m_rng) < m.jamDuty ? m.jamY0 : 0.0);
        const double pulses = m.clock * m.tauC / m.nTx; // aperture hopping: equal share per transmitter
        for (uint32_t t = 0; t < m.nTx; ++t)
        {
            double g = 0;
            for (uint32_t r = 0; r < m.nRx; ++r)
            {
                g += ga(m_rng) * gb(m_rng) / m.nRx;
            }
            g = m_blocked ? 0.0 : g;
            for (int k = 0; k < 3; ++k)
            {
                const double s = -std::expm1(-m_fk.mu[k] * m.eta * g);
                const double ok = 0.5 * y0 + (1 - m.eMis) * (1 - y0) * s;
                const double bad = 0.5 * y0 + m.eMis * (1 - y0) * s;
                const double w = pulses * m_fk.p[k];
                const double x = m.qx * m.qx, z = (1 - m.qx) * (1 - m.qx);
                const double ex = Poisson(w * x * bad), ez = Poisson(w * z * bad);
                m_c.mx[k] += ex;
                m_c.mz[k] += ez;
                m_c.nx[k] += ex + Poisson(w * x * ok);
                m_c.nz[k] += ez + Poisson(w * z * ok);
            }
        }
        if (++m_slot == m.slots)
        {
            Simulator::ScheduleNow(&KeyTide::PostProcess, this, m_c);
            m_c = Counts();
            m_slot = 0;
            ++blocks;
        }
        Simulator::Schedule(Seconds(m.tauC), &KeyTide::Slot, this);
    }

    bool Spend(uint32_t bits, bool failing)
    {
        pads += bits;
        padsFail += failing ? bits : 0;
        return Debit(bits);
    }

    /// Six-message exchange. Failed blocks stop after parameter estimation (message 3).
    void PostProcess(Counts c)
    {
        const double t0 = Simulator::Now().GetSeconds();
        const double nx = c.nx[0] + c.nx[1] + c.nx[2], nz = c.nz[0] + c.nz[1] + c.nz[2];
        const double sift = m.qx * m.qx + (1 - m.qx) * (1 - m.qx);
        const double det = std::max((nx + nz) / sift, 1.0);
        const double gate = det / (m.clock * m.tauC * m.slots);
        const uint32_t sig = m.mode == PQC ? 3309 : m.tag / 8;
        const uint32_t each = m.mode == GATED ? 0 : sig;
        const bool ok = m_fk.Length(c) >= m.ell;
        if (m.mode == PER_MESSAGE)
        {
            Spend((ok ? 6 : 3) * m.tag, !ok);
        }
        const double mm = c.mx[0] + c.mx[1] + c.mx[2];
        const uint64_t ec = nx > 0 ? uint64_t(m.fec * nx * H2(std::min(mm / nx, 0.5)) / 8) : 0;
        const Time proc = Seconds(nx / m.procRate);
        // 1: Bob's detections (entropy-coded gaps + basis); 2: Alice's bases and intensities; 3: test bits
        m_ba->Send(uint64_t(det * (H2(gate) / gate + 1) / 8) + each, [=, this]() {
            m_ab->Send(uint64_t(det * 2.2 / 8) + each, [=, this]() {
                m_ba->Send(uint64_t(nz / 8) + each, [=, this]() {
                    if (!ok)
                    {
                        return; // public abort; the gated mode has spent nothing
                    }
                    // 4: syndrome + verification hash + PA seed; 5, 6: confirmation and closing tags
                    m_ab->Send(ec + 16 + uint64_t((nx + m.ell) / 8) + each, [=, this]() {
                        Simulator::Schedule(proc, [=, this]() {
                            if (m.mode == GATED)
                            {
                                Spend(2 * m.tag, false);
                            }
                            m_ba->Send(16 + sig, [=, this]() {
                                m_ab->Send(16 + sig, [=, this]() {
                                    m_lat.push_back(Simulator::Now().GetSeconds() - t0);
                                    ++pass;
                                    Credit(m.ell);
                                });
                            });
                        });
                    });
                });
            });
        });
    }

    void Credit(uint32_t bits)
    {
        m_pool += bits;
        if (m_pool > m.cap)
        {
            spilled += m_pool - m.cap;
            m_pool = m.cap;
        }
    }

    bool Debit(uint32_t bits)
    {
        if (m_pool >= bits)
        {
            m_pool -= bits;
            return true;
        }
        if (!m_unlocking)
        {
            ++starve;
            if (firstStarve < 0)
            {
                firstStarve = Simulator::Now().GetSeconds();
            }
            if (m_unlocks > 0)
            {
                // challenge index + helper data one way, one-time confirmation back
                m_unlocking = true;
                --m_unlocks;
                m_ab->Send(4 * 128 + 32, [this]() {
                    m_ba->Send(32, [this]() {
                        m_unlocking = false;
                        Credit(m.pufBits);
                    });
                });
            }
            else if (deadAt < 0)
            {
                deadAt = Simulator::Now().GetSeconds();
            }
        }
        return false;
    }

    void Rekey()
    {
        ++rekeys;
        denied += Debit(m.rekey) ? 0 : 1;
        Simulator::Schedule(Seconds(m.rekey / m.demand), &KeyTide::Rekey, this);
    }

    Params m;
    Pipe *m_ab, *m_ba;
    std::mt19937_64 m_rng;
    FiniteKey m_fk;
    Counts m_c;
    uint32_t m_slot{0};
    int64_t m_pool;
    uint32_t m_unlocks;
    bool m_blocked{false}, m_unlocking{false};
    std::vector<double> m_lat;
};

int main(int argc, char* argv[])
{
    Params p;
    std::string counts;
    CommandLine cmd(__FILE__);
#define ARG(f) cmd.AddValue(#f, #f, p.f)
    ARG(nTx); ARG(nRx); ARG(slots); ARG(tauC); ARG(alpha); ARG(beta); ARG(eta); ARG(y0); ARG(eMis);
    ARG(clock); ARG(mu1); ARG(mu2); ARG(mu3); ARG(p1); ARG(p2); ARG(qx); ARG(epsSec); ARG(epsCor);
    ARG(fec); ARG(ell); ARG(cap); ARG(rekey); ARG(tag); ARG(mode); ARG(demand); ARG(pufBits);
    ARG(pufUnlocks); ARG(clearMean); ARG(blockMean); ARG(jamDuty); ARG(jamY0); ARG(stations);
    ARG(stationRate); ARG(duration); ARG(procRate); ARG(seed);
#undef ARG
    cmd.AddValue("counts", "12 comma-separated counts nx,mx,nz,mz: print the key length and exit", counts);
    cmd.Parse(argc, argv);

    if (!counts.empty())
    {
        FiniteKey fk{{p.mu1, p.mu2, p.mu3}, {p.p1, p.p2, 1 - p.p1 - p.p2}, p.epsSec, p.epsCor, p.fec};
        std::stringstream ss(counts);
        Counts c;
        std::string tok;
        for (Vec3* v : {&c.nx, &c.mx, &c.nz, &c.mz})
        {
            for (double& x : *v)
            {
                std::getline(ss, tok, ',');
                x = std::stod(tok);
            }
        }
        std::cout.precision(12);
        std::cout << fk.Length(c) << std::endl;
        return 0;
    }

    RngSeedManager::SetRun(p.seed);
    Config::SetDefault("ns3::TcpSocket::SndBufSize", UintegerValue(1 << 20));
    Config::SetDefault("ns3::TcpSocket::RcvBufSize", UintegerValue(1 << 20));
    Config::SetDefault("ns3::TcpSocket::SegmentSize", UintegerValue(1400));

    NodeContainer nodes;
    nodes.Create(2 + p.stations);
    WifiHelper wifi;
    wifi.SetStandard(WIFI_STANDARD_80211n);
    wifi.SetRemoteStationManager("ns3::ConstantRateWifiManager",
                                 "DataMode", StringValue("HtMcs7"), "ControlMode", StringValue("HtMcs0"));
    YansWifiPhyHelper phy;
    phy.SetChannel(YansWifiChannelHelper::Default().Create());
    phy.Set("ChannelSettings", StringValue("{36, 20, BAND_5GHZ, 0}"));
    WifiMacHelper mac;
    mac.SetType("ns3::AdhocWifiMac");
    auto dev = wifi.Install(phy, mac, nodes);
    MobilityHelper mob;
    mob.SetPositionAllocator("ns3::GridPositionAllocator", "DeltaX", DoubleValue(8), "DeltaY", DoubleValue(8),
                             "GridWidth", UintegerValue(4));
    mob.Install(nodes);
    InternetStackHelper().Install(nodes);
    Ipv4AddressHelper ip;
    ip.SetBase("10.1.0.0", "255.255.255.0");
    auto ifs = ip.Assign(dev);

    // Contending IoT stations: Poisson-like on/off UDP towards the next station.
    for (uint32_t s = 0; s < p.stations; ++s)
    {
        const uint32_t to = 2 + (s + 1) % p.stations;
        OnOffHelper src("ns3::UdpSocketFactory", InetSocketAddress(ifs.GetAddress(to), 9));
        src.SetConstantRate(DataRate(uint64_t(2 * p.stationRate)), 1000);
        src.SetAttribute("OnTime", StringValue("ns3::ExponentialRandomVariable[Mean=0.05]"));
        src.SetAttribute("OffTime", StringValue("ns3::ExponentialRandomVariable[Mean=0.05]"));
        src.Install(nodes.Get(2 + s)).Start(Seconds(0.1));
        PacketSinkHelper("ns3::UdpSocketFactory", InetSocketAddress(Ipv4Address::GetAny(), 9))
            .Install(nodes.Get(2 + s));
    }

    Pipe ab, ba;
    ab.Open(nodes.Get(0), nodes.Get(1), ifs.GetAddress(1), 5001);
    ba.Open(nodes.Get(1), nodes.Get(0), ifs.GetAddress(0), 5002);
    KeyTide sys(p, &ab, &ba);
    Simulator::Schedule(Seconds(0.5), &KeyTide::Start, &sys);
    Simulator::Stop(Seconds(p.duration + 0.5));
    SystemWallClockMs clock;
    clock.Start();
    Simulator::Run();
    sys.Report(clock.End() / 1e3);
    Simulator::Destroy();
    return 0;
}
