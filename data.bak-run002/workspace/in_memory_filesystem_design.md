# In-Memory File System Design

## Overview
This document outlines the design for an in-memory file system implemented in Python. The system will simulate a hierarchical file structure with support for files and directories, including basic operations like creation, reading, writing, and traversal.

## Class Structure

### `FileSystemNode`
Base class representing a node in the file system tree.

```python
class FileSystemNode:
    def __init__(self, name: str, parent=None):
        self.name = name
        self.parent = parent
        self.children = {}
        self.is_directory = False
        
    def get_path(self) -> str:
        # Returns the full path of this node
        pass
        
    def add_child(self, child):
        # Adds a child node
        pass
        
    def remove_child(self, name):
        # Removes a child node by name
        pass
```

### `File`
Represents a file in the file system.

```python
class File(FileSystemNode):
    def __init__(self, name: str, parent=None):
        super().__init__(name, parent)
        self.is_directory = False
        self.content = ""
        
    def read(self) -> str:
        # Returns the content of the file
        return self.content
        
    def write(self, content: str):
        # Writes content to the file
        self.content = content
        
    def append(self, content: str):
        # Appends content to the file
        self.content += content
```

### `Directory`
Represents a directory in the file system.

```python
class Directory(FileSystemNode):
    def __init__(self, name: str, parent=None):
        super().__init__(name, parent)
        self.is_directory = True
        
    def list_contents(self) -> list:
        # Returns a list of names of all children
        return list(self.children.keys())
        
    def get_child(self, name: str) -> FileSystemNode:
        # Returns a child node by name
        return self.children.get(name)
        
    def create_file(self, name: str) -> File:
        # Creates a new file in this directory
        file = File(name, self)
        self.add_child(file)
        return file
        
    def create_directory(self, name: str) -> Directory:
        # Creates a new directory in this directory
        dir = Directory(name, self)
        self.add_child(dir)
        return dir
```

### `InMemoryFileSystem`
Main class managing the entire file system.

```python
class InMemoryFileSystem:
    def __init__(self):
        self.root = Directory('/')
        self.current_path = '/'
        
    def cd(self, path: str):
        # Changes the current directory
        pass
        
    def ls(self) -> list:
        # Lists contents of current directory
        pass
        
    def mkdir(self, path: str):
        # Creates a new directory at the specified path
        pass
        
    def touch(self, path: str):
        # Creates a new file at the specified path
        pass
        
    def cat(self, path: str) -> str:
        # Reads and returns the content of a file
        pass
        
    def echo(self, content: str, path: str):
        # Writes content to a file
        pass
```

## Example Usage

```python
# Initialize the file system
fs = InMemoryFileSystem()

# Create directories
fs.mkdir('/home')
fs.mkdir('/home/user')

# Create and write to a file
fs.echo('Hello, World!', '/home/user/test.txt')

# Read the file
content = fs.cat('/home/user/test.txt')
print(content)  # Output: Hello, World!

# List directory contents
fs.cd('/home/user')
contents = fs.ls()
print(contents)  # Output: ['test.txt']
```

## Key Features
- Hierarchical file structure with directories and files
- Support for file reading and writing
- Path navigation and management
- Basic file system operations (mkdir, touch, ls, etc.)
- Proper handling of relative and absolute paths

## Implementation Notes
- All paths are stored as strings
- The root directory is represented as '/'
- File and directory names must be unique within their parent container
- Operations should handle invalid paths gracefully with appropriate error messages
