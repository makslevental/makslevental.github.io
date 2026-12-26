#include <algorithm>
#include <cassert>
#include <functional>
#include <map>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

namespace games_test {

// 877: max (mover - other) on piles[i..j].
inline int stone_diff(const std::vector<int>& piles) {
    int n = piles.size();
    std::vector<std::vector<int>> best(n + 1, std::vector<int>(n + 1, 0));
    for (int len = 1; len <= n; len++)
        for (int i = 0; i + len <= n; i++) {
            int j = i + len - 1;
            int take_left = piles[i] - (i + 1 <= j ? best[i + 1][j] : 0);
            int take_right = piles[j] - (i <= j - 1 ? best[i][j - 1] : 0);
            best[i][j] = std::max(take_left, take_right);
        }
    return best[0][n - 1];
}

inline int xor_all(const std::vector<int>& v) {
    int r = 0;
    for (int x : v) r ^= x;
    return r;
}

// 810: board kept sorted.
inline bool xor_brute(const std::vector<int>& board, std::map<std::vector<int>, bool>& memo) {
    if (xor_all(board) == 0) return true;
    if (auto it = memo.find(board); it != memo.end()) return it->second;
    bool win = false;
    for (std::size_t i = 0; i < board.size() && !win; i++) {
        std::vector<int> rest = board;
        rest.erase(rest.begin() + i);
        if (xor_all(rest) != 0 && !xor_brute(rest, memo)) win = true;
    }
    return memo[board] = win;
}

// 1908: piles kept sorted.
inline bool nim_brute(const std::vector<int>& piles, std::map<std::vector<int>, bool>& memo) {
    if (auto it = memo.find(piles); it != memo.end()) return it->second;
    bool win = false;
    for (std::size_t i = 0; i < piles.size() && !win; i++)
        for (int q = 0; q < piles[i] && !win; q++) {
            std::vector<int> nxt = piles;
            nxt[i] = q;
            std::sort(nxt.begin(), nxt.end());
            if (!nim_brute(nxt, memo)) win = true;
        }
    return memo[piles] = win;
}

// 294.
inline bool flip_brute(std::string& s, std::unordered_map<std::string, bool>& memo) {
    if (auto it = memo.find(s); it != memo.end()) return it->second;
    bool win = false;
    for (std::size_t i = 0; i + 1 < s.size() && !win; i++)
        if (s[i] == '+' && s[i + 1] == '+') {
            s[i] = s[i + 1] = '-';
            if (!flip_brute(s, memo)) win = true;
            s[i] = s[i + 1] = '+';
        }
    return memo[s] = win;
}

// Calls f on every sorted vector of `len` values from [lo, hi].
inline void for_each_multiset(int len, int lo, int hi, const std::function<void(const std::vector<int>&)>& f) {
    std::vector<int> cur;
    std::function<void(int)> rec = [&](int start) {
        if ((int)cur.size() == len) {
            f(cur);
            return;
        }
        for (int v = start; v <= hi; v++) {
            cur.push_back(v);
            rec(v);
            cur.pop_back();
        }
    };
    rec(lo);
}

}  // namespace games_test

void test_games() {
    using namespace games_test;
    std::mt19937 rng(0);

    // 292
    {
        std::vector<bool> win(2001, false);
        for (int n = 1; n <= 2000; n++)
            for (int k = 1; k <= 3 && k <= n; k++)
                if (!win[n - k]) win[n] = true;
        for (int n = 1; n <= 2000; n++) assert(can_win_nim(n) == win[n]);
        assert(can_win_nim(2147483647) && !can_win_nim(2147483644));
    }

    // 877
    {
        assert(stone_game({5, 3, 4, 5}) && stone_game({3, 7, 2, 3}));
        std::uniform_int_distribution<int> val(1, 20);
        int cases = 0;
        for (int len = 2; len <= 12; len += 2)
            for (int t = 0; t < 300; t++) {
                std::vector<int> piles(len);
                for (int& p : piles) p = val(rng);
                int total = 0;
                for (int p : piles) total += p;
                if (total % 2 == 0) continue;
                cases++;
                assert((stone_diff(piles) > 0) == stone_game(piles));
            }
        assert(cases > 500);
    }

    // 1025
    {
        std::vector<bool> win(1001, false);
        for (int n = 2; n <= 1000; n++)
            for (int x = 1; x < n; x++)
                if (n % x == 0 && !win[n - x]) win[n] = true;
        for (int n = 1; n <= 1000; n++) assert(divisor_game(n) == win[n]);
    }

    // 810
    {
        assert(!xor_game({1, 1, 2}) && xor_game({0, 1}) && xor_game({1, 2, 3}));
        std::map<std::vector<int>, bool> memo;
        for (int len = 1; len <= 7; len++)
            for_each_multiset(len, 0, 7, [&](const std::vector<int>& b) {
                assert(xor_game(b) == xor_brute(b, memo));
            });
    }

    // 1908
    {
        assert(nim_game({1}) && !nim_game({1, 1}) && !nim_game({1, 2, 3}));
        std::map<std::vector<int>, bool> memo;
        for (int len = 1; len <= 5; len++)
            for_each_multiset(len, 1, 7, [&](const std::vector<int>& p) {
                assert(nim_game(p) == nim_brute(p, memo));
            });
    }

    // 294
    {
        assert(can_win("++++") && !can_win("+") && !can_win("+++++") && !can_win("++++-++++"));
        std::unordered_map<std::string, bool> memo;
        for (int len = 1; len <= 14; len++)
            for (int mask = 0; mask < (1 << len); mask++) {
                std::string s(len, '-');
                for (int i = 0; i < len; i++)
                    if (mask >> i & 1) s[i] = '+';
                std::string t = s;
                assert(can_win(s) == flip_brute(t, memo));
            }
        std::uniform_int_distribution<int> coin(0, 2);
        for (int t = 0; t < 200; t++) {
            std::string s(60, '+');
            for (char& c : s)
                if (coin(rng) == 0) c = '-';
            (void)can_win(s);
        }
    }
}
