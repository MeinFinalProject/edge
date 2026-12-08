#include "console.hpp"
#include <cctype>
#include <conio.h> // _kbhit, _getch (khusus Windows)
#include <iostream>
#include <stdexcept>
#include "common/text.hpp"

namespace FaceRuntime::App
{
    std::string ReadLine(std::string_view prompt)
    {
        std::cout << prompt << std::flush;
        std::string line;
        if (!std::getline(std::cin, line))
        {
            throw std::runtime_error("input konsol ditutup.");
        }
        return Common::Trim(line);
    }

    bool AskYesNo(std::string_view question)
    {
        std::string answer = ReadLine(std::string(question) + " [y/N] ");
        for (char &ch : answer)
        {
            ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
        }
        return answer == "y" || answer == "ya";
    }

    bool KeyPressed(char &key)
    {
        if (_kbhit() == 0)
        {
            return false;
        }
        key = static_cast<char>(_getch());
        return true;
    }
}
