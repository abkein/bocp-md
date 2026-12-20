#pragma once

#include <cerrno>
#include <filesystem>
#include <fstream>
#include <ios>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>
namespace bocp {
  inline std::string safe_strerror(const int errnum) {
    return std::generic_category().message(errnum);
  }

  class Output {
   public:
    static void check_path(const std::string& filename, const bool overwrite, const char* existing_file_hint = "use --overwrite") {
      if (!overwrite && std::filesystem::exists(filename)) {
        throw std::runtime_error("Cannot create " + filename + ": file already exists (" + existing_file_hint + ")");
      }
    }
    Output(std::string filename, const bool overwrite) : path(std::move(filename)) {
      check_path(path, overwrite);
      open(overwrite);
    }
    ~Output()                        = default;
    Output(const Output&)            = delete;
    Output(Output&&)                 = delete;
    Output& operator=(const Output&) = delete;
    Output& operator=(Output&&)      = delete;
    void write(const std::string& text) {
      file << text;
      file.flush();
      if (!file) { throw std::runtime_error("Failed to write " + path + ": " + safe_strerror(errno)); }
    }
    void close() {
      file.close();
      if (!file) { throw std::runtime_error("Failed to close " + path + ": " + safe_strerror(errno)); }
    }
    void replace(const std::string& text) {
      close();
      open(true);
      write(text);
    }

   private:
    void open(const bool overwrite) {
      file.open(path, std::ios::out | (overwrite ? std::ios::trunc : std::ios::noreplace));
      if (!file) { throw std::runtime_error("Cannot create " + path + ": " + safe_strerror(errno)); }
    }
    std::ofstream file;
    std::string path;
  };

  inline void check_trajectory_output(const std::string& path, const bool overwrite) {
    namespace fs = std::filesystem;
    Output::check_path(path, overwrite);
    if ((fs::exists(path) || fs::is_symlink(path)) && !fs::is_regular_file(fs::path(path) / "md.idx")) {
      throw std::invalid_argument("Expected an existing BP dataset to overwrite at " + path);
    }
  }
}    // namespace bocp
