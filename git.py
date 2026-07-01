import subprocess


class GitManager:
    def __init__(self):
        return
        
        
    

    def _run_git_command(self, command: list, operation_name: str) -> bool:
        """Execute a Git command with error handling."""
        try:
            result = subprocess.run(
                command,
                check=True,
                capture_output=True,
                text=True,
            )
            print(f"✅ Successfully {operation_name}")
            return True
        except subprocess.CalledProcessError as e:
            print(f"❌ Error during {operation_name}: {e.stderr.strip()}")
            return False

    def add_all(self) -> bool:
        """Stage all changes in Git."""
        return self._run_git_command(
            ['git', 'add', '.'],
            "staged all changes"
        )

    def commit(self, message: str) -> bool:
        """Commit changes with a message."""
        if not message.strip():
            print("❌ Error: Commit message cannot be empty")
            return False
        
        return self._run_git_command(
            ['git', 'commit', '-m', message],
            f"committed changes: '{message}'"
        )

    def push(self) -> bool:
        """Push changes to remote repository."""
        return self._run_git_command(
            ['git', 'push'],
            "pushed changes to remote"
        )

    def execute_workflow(self, commit_message: str) -> bool:
        """
        Execute full Git workflow (add, commit, push).
        
        Args:
            commit_message: Message for the Git commit
            
        Returns:
            bool: True if all operations succeeded, False otherwise
        """
        success = all([
            self.add_all(),
            self.commit(commit_message),
            self.push()
        ])
        status_message = "completed successfully" if success else "failed"
        print(f"🎉 Git workflow {status_message}")
        return success




if __name__ == "__main__":
    git_manager = GitManager()
    git_manager.execute_workflow("add repeat value")