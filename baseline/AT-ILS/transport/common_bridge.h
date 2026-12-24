struct CommonInitialization {
    std::int64_t started_ns{}, finished_ns{};
    unsigned count{}, dimension{};
    Schedule best;
    std::vector<InitialEvent> events;

    explicit CommonInitialization(const char* path) {
        std::ifstream input(path);
        std::string magic;
        unsigned event_count;
        if (!(input >> magic >> started_ns >> finished_ns >> count >> dimension >> event_count) ||
            magic != "BCND_COMMON_C1" || started_ns <= 0 || finished_ns < started_ns ||
            count != 128 || dimension < 2 || event_count < 1 || event_count > count)
            throw std::runtime_error("invalid common initialization header");
        best.resize(dimension);
        for (auto& node : best)
            if (!(input >> node)) throw std::runtime_error("truncated common winning order");
        double previous = 0;
        Penalty score = static_cast<Penalty>(dimension) + 1;
        unsigned previous_count = 0;
        for (unsigned i = 0; i < event_count; ++i) {
            std::int64_t completed_ns;
            InitialEvent event;
            if (!(input >> completed_ns >> event.score >> event.count) ||
                completed_ns <= started_ns || completed_ns > finished_ns)
                throw std::runtime_error("invalid common event time");
            event.seconds = static_cast<double>(completed_ns - started_ns) / 1e9;
            if (event.seconds <= previous || event.score >= score || event.score < 0 ||
                event.count <= previous_count || event.count > count)
                throw std::runtime_error("invalid common improvement sequence");
            previous = event.seconds;
            score = event.score;
            previous_count = event.count;
            events.push_back(event);
        }
        std::string extra;
        if (input >> extra) throw std::runtime_error("trailing common initialization data");
    }

    Clock::time_point started() const {
        return Clock::time_point(std::chrono::nanoseconds(started_ns));
    }

    void install(Timetable& table, double limit) const {
        if (!table.structural(best) || events.front().count != 1 ||
            events.back().seconds > limit)
            throw std::runtime_error("common initialization contract differs");
        table.start = best;
        table.initial_events = events;
        table.initial_count = table.initial_target = count;
        table.initial_best = events.back().score;
        table.initialization_complete = true;
        table.initialization_finished_s = static_cast<double>(finished_ns-started_ns) / 1e9;
    }
};
